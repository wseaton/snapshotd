//! Authenticated HTTP/1.1 upgrade tunnel between peer daemons via kube-rbac-proxy.
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::fs;
use std::net::SocketAddr;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, ensure};
use http_body_util::{BodyExt, Empty, Full};
use hyper::body::{Bytes, Incoming};
use hyper::header::{AUTHORIZATION, CONNECTION, HOST, HeaderMap, HeaderValue, UPGRADE};
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use openssl::ssl::{SslConnector, SslMethod, SslVersion};
use openssl::x509::X509;
use openssl::x509::store::X509StoreBuilder;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{sleep, timeout};
use tokio_openssl::SslStream;
use tracing::{Instrument, debug, warn};

use crate::encrypt::TransferKey;
use crate::node::environment::Environment;
use crate::node::manifest::{ImageId, pull_refusal};
use crate::store::RevisionKey;
use crate::topology::Place;

const PROTOCOL: &str = "snapshotd-transfer/1";
const ROUTE: &str = "/v1/checkpoints/";
const ENCRYPT_HEADER: &str = "x-snapshotd-encrypt";
const ENCRYPT_NONE: &str = "none";
const LAST_WORDS: Duration = Duration::from_secs(5);
/// FIPS-approved TLS 1.3 cipher suite with 256-bit symmetric PQ security.
const FIPS_TLS13_CIPHERSUITES: &str = "TLS_AES_256_GCM_SHA384";
/// FIPS-approved TLS 1.3 key-exchange groups, preferring NIST hybrid PQ
/// (ML-KEM + P-384/P-256) and falling back to classical P-384 (no 256-bit ECC KEX).
const FIPS_PQ_GROUPS: &str = "SecP384r1MLKEM1024:SecP256r1MLKEM768:secp384r1";
/// Default non-FIPS TLS 1.3 key-exchange groups: prefers NIST hybrid PQ, then
/// X25519MLKEM768 (for Go 1.24/1.25 peers), before falling back to P-384.
const PQ_GROUPS: &str = "SecP384r1MLKEM1024:SecP256r1MLKEM768:X25519MLKEM768:secp384r1";
/// Classical FIPS-approved fallback when running against OpenSSL < 3.5.
const FIPS_CLASSICAL_GROUPS: &str = "secp384r1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum TlsMinVersion {
    #[value(name = "1.2")]
    Tls12,
    #[value(name = "1.3")]
    Tls13,
}

impl TlsMinVersion {
    fn ssl_version(self) -> SslVersion {
        match self {
            Self::Tls12 => SslVersion::TLS1_2,
            Self::Tls13 => SslVersion::TLS1_3,
        }
    }
}

fn fips_enabled() -> bool {
    // SAFETY: `EVP_default_properties_is_fips_enabled(NULL)` queries the
    // default library context and requires no invariants.
    unsafe { openssl_sys::EVP_default_properties_is_fips_enabled(std::ptr::null_mut()) == 1 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NoImage,
    Busy,
}

pub struct Tunnel {
    pub socket: UnixStream,
    pub key: Option<TransferKey>,
}

pub type Work = Box<dyn FnOnce(Tunnel) -> Result<()> + Send>;

/// What a daemon says about a revision without handing it over.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Status {
    pub held: bool,
    /// Transfers the daemon could start now.
    pub free_lanes: usize,
    pub place: Place,
    /// The environment the held checkpoint was taken in. `None` when the
    /// checkpoint records none or the daemon is older than this field.
    #[serde(default)]
    pub environment: Option<Environment>,
    /// The held checkpoint's id. `None` when the checkpoint records none
    /// or the daemon is older than this field.
    #[serde(default)]
    pub image: Option<ImageId>,
}

impl Status {
    /// Why a node in `node` that condemned `condemned` should not pull the
    /// held checkpoint, or `None` if it may.
    pub fn refusal(&self, node: &Environment, condemned: &BTreeSet<ImageId>) -> Option<String> {
        pull_refusal(self.environment.as_ref(), self.image, node, condemned)
    }
}

#[tonic::async_trait]
pub trait Holder: Send + Sync + 'static {
    async fn authorize(&self, token: &str, revision: &RevisionKey) -> Result<(), StatusCode>;
    fn status(&self, revision: &RevisionKey) -> Status;
    /// Decide whether to hand `revision` over, and what to do with the
    /// connection if so.
    fn admit(&self, revision: &RevisionKey) -> Result<Work, Refusal>;
    /// Whether this holder requires per-chunk AES-256-GCM encryption on the
    /// NIXL data plane.
    fn encrypt_transfers(&self) -> bool {
        true
    }
}

pub struct Identity {
    pub token_file: PathBuf,
    pub ca_file: PathBuf,
    pub server_name: String,
    pub min_tls_version: TlsMinVersion,
    pub tls_groups: Option<String>,
    pub encrypt_transfer: bool,
    pub connect_timeout: Duration,
    pub answer_timeout: Duration,
}

impl Identity {
    fn connector(&self) -> Result<SslConnector> {
        let pem =
            fs::read(&self.ca_file).with_context(|| format!("read {}", self.ca_file.display()))?;
        let authorities = X509::stack_from_pem(&pem)
            .with_context(|| format!("parse {}", self.ca_file.display()))?;
        ensure!(
            !authorities.is_empty(),
            "{} holds no certificate",
            self.ca_file.display()
        );
        let mut trusted = X509StoreBuilder::new()?;
        for authority in authorities {
            trusted.add_cert(authority)?;
        }
        let mut connector = SslConnector::builder(SslMethod::tls_client())?;
        connector.set_cert_store(trusted.build());
        connector.set_min_proto_version(Some(self.min_tls_version.ssl_version()))?;
        connector.set_ciphersuites(FIPS_TLS13_CIPHERSUITES)?;
        if let Some(groups) = &self.tls_groups {
            connector
                .set_groups_list(groups)
                .with_context(|| format!("invalid peer TLS groups {groups:?}"))?;
        } else {
            let preferred = if fips_enabled() {
                FIPS_PQ_GROUPS
            } else {
                PQ_GROUPS
            };
            let groups = match self.min_tls_version {
                TlsMinVersion::Tls13 => preferred.to_string(),
                // TLS 1.2 checks `supported_groups` against the server's ECDSA cert curve too.
                TlsMinVersion::Tls12 => format!("{preferred}:prime256v1"),
            };
            if connector.set_groups_list(&groups).is_err() {
                let fallback = match self.min_tls_version {
                    TlsMinVersion::Tls13 => FIPS_CLASSICAL_GROUPS,
                    TlsMinVersion::Tls12 => "secp384r1:prime256v1",
                };
                warn!(
                    groups = fallback,
                    "system OpenSSL lacks ML-KEM groups; falling back to classical FIPS groups"
                );
                connector.set_groups_list(fallback)?;
            }
        }
        connector.set_alpn_protos(b"\x08http/1.1")?;
        Ok(connector.build())
    }

    fn token(&self) -> Result<String> {
        let token = fs::read_to_string(&self.token_file)
            .with_context(|| format!("read {}", self.token_file.display()))?;
        ensure!(
            !token.trim().is_empty(),
            "{} is empty",
            self.token_file.display()
        );
        Ok(token.trim().to_string())
    }
}

struct BridgeGuard {
    socket: UnixStream,
    tasks: Vec<tokio::task::AbortHandle>,
}
impl Drop for BridgeGuard {
    fn drop(&mut self) {
        // Also wake synchronous lane workers when the async caller is cancelled.
        let _ = self.socket.shutdown(std::net::Shutdown::Both);
        for task in &self.tasks {
            task.abort();
        }
    }
}

async fn carry<T: Send + 'static>(
    remote: impl AsyncRead + AsyncWrite + Send + 'static,
    key: Option<TransferKey>,
    work: impl FnOnce(Tunnel) -> Result<T> + Send + 'static,
) -> Result<T> {
    carry_within(remote, key, work, Duration::from_secs(900)).await
}

async fn carry_within<T: Send + 'static>(
    remote: impl AsyncRead + AsyncWrite + Send + 'static,
    key: Option<TransferKey>,
    work: impl FnOnce(Tunnel) -> Result<T> + Send + 'static,
    within: Duration,
) -> Result<T> {
    let (ours, theirs) = tokio::net::UnixStream::pair().context("make a socket pair")?;
    let theirs = theirs.into_std().context("hand over a socket")?;
    theirs.set_nonblocking(false)?;
    theirs.set_read_timeout(Some(Duration::from_secs(60)))?;
    theirs.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut guard = BridgeGuard {
        socket: theirs.try_clone()?,
        tasks: Vec::new(),
    };
    let (mut from_work, mut to_work) = ours.into_split();
    let (mut from_remote, mut to_remote) = tokio::io::split(remote);
    let mut outbound = tokio::spawn(async move {
        tokio::io::copy(&mut from_work, &mut to_remote).await?;
        to_remote.shutdown().await
    });
    let inbound = tokio::spawn(async move {
        let _ = tokio::io::copy(&mut from_remote, &mut to_work).await;
        let _ = to_work.shutdown().await;
    });
    guard.tasks.push(outbound.abort_handle());
    guard.tasks.push(inbound.abort_handle());
    let outcome = timeout(
        within,
        tokio::task::spawn_blocking(move || {
            work(Tunnel {
                socket: theirs,
                key,
            })
        }),
    )
    .await
    .context("peer transfer timed out")?;
    // The guard holds a duplicate of the worker's socket. Close its write
    // side so normal completion drains immediately instead of waiting for EOF.
    let _ = guard.socket.shutdown(std::net::Shutdown::Write);
    let _ = timeout(LAST_WORDS, &mut outbound).await;
    outcome.context("the work on a peer connection panicked")?
}

fn asks_to_upgrade(headers: &HeaderMap) -> bool {
    headers.get(UPGRADE).is_some_and(|protocol| {
        protocol
            .as_bytes()
            .eq_ignore_ascii_case(PROTOCOL.as_bytes())
    })
}

fn asks_no_encrypt(headers: &HeaderMap) -> bool {
    headers
        .get(ENCRYPT_HEADER)
        .is_some_and(|v| v.as_bytes().eq_ignore_ascii_case(ENCRYPT_NONE.as_bytes()))
}

async fn answer(mut request: Request<Incoming>, holder: &impl Holder) -> Response<Full<Bytes>> {
    let status = |status| {
        let mut response = Response::new(Full::default());
        *response.status_mut() = status;
        response
    };
    let revision = request
        .uri()
        .path()
        .strip_prefix(ROUTE)
        .and_then(|name| name.parse::<RevisionKey>().ok());
    let Some(revision) = revision.filter(|_| request.method() == Method::GET) else {
        return status(StatusCode::NOT_FOUND);
    };
    let token = match crate::access::bearer(
        request
            .headers()
            .get("x-snapshotd-authorization")
            .and_then(|value| value.to_str().ok()),
    ) {
        Ok(token) => token,
        Err(_) => return status(StatusCode::UNAUTHORIZED),
    };
    if let Err(code) = holder.authorize(token, &revision).await {
        return status(code);
    }
    if !asks_to_upgrade(request.headers()) {
        return match serde_json::to_vec(&holder.status(&revision)) {
            Ok(body) => Response::new(Full::from(body)),
            Err(_) => status(StatusCode::INTERNAL_SERVER_ERROR),
        };
    }
    let encrypt = holder.encrypt_transfers() || !asks_no_encrypt(request.headers());
    let work = match holder.admit(&revision) {
        Ok(work) => work,
        Err(Refusal::NoImage) => return status(StatusCode::NOT_FOUND),
        Err(Refusal::Busy) => return status(StatusCode::SERVICE_UNAVAILABLE),
    };
    tokio::spawn(
        async move {
            let outcome = async {
                let upgraded = hyper::upgrade::on(&mut request)
                    .await
                    .context("upgrade the connection")?;
                let mut upgraded = TokioIo::new(upgraded);
                let key = if encrypt {
                    let key = TransferKey::generate()?;
                    upgraded
                        .write_all(key.as_bytes())
                        .await
                        .context("send the transfer key")?;
                    Some(key)
                } else {
                    None
                };
                carry(upgraded, key, work).await
            };
            if let Err(error) = outcome.await {
                warn!(%revision, error = %format_args!("{error:#}"), "a peer's request failed");
            }
        }
        .in_current_span(),
    );
    let mut response = status(StatusCode::SWITCHING_PROTOCOLS);
    let headers = response.headers_mut();
    headers.insert(CONNECTION, HeaderValue::from_static("upgrade"));
    headers.insert(UPGRADE, HeaderValue::from_static(PROTOCOL));
    if !encrypt {
        headers.insert(ENCRYPT_HEADER, HeaderValue::from_static(ENCRYPT_NONE));
    }
    response
}

pub async fn serve(listener: TcpListener, holder: Arc<impl Holder>) {
    loop {
        let stream = match listener.accept().await {
            Ok((stream, _)) if stream.set_nodelay(true).is_ok() => stream,
            Ok(_) => continue,
            Err(error) => {
                warn!(%error, "could not accept a peer");
                sleep(Duration::from_secs(1)).await;
                continue;
            }
        };
        let holder = Arc::clone(&holder);
        tokio::spawn(async move {
            let service = service_fn(move |request| {
                let holder = Arc::clone(&holder);
                async move { Ok::<_, Infallible>(answer(request, holder.as_ref()).await) }
            });
            let served = hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service)
                .with_upgrades();
            if let Err(error) = served.await {
                debug!(%error, "a peer connection ended badly");
            }
        });
    }
}

type Sender = hyper::client::conn::http1::SendRequest<Empty<Bytes>>;

/// An HTTP connection to the proxy at `peer`, its certificate checked.
async fn open(peer: SocketAddr, identity: &Identity) -> Result<Sender> {
    let ssl = identity
        .connector()?
        .configure()?
        .into_ssl(&identity.server_name)?;
    let tcp = timeout(identity.connect_timeout, TcpStream::connect(peer))
        .await
        .context("connecting took too long")?
        .context("connect")?;
    tcp.set_nodelay(true)?;
    let mut tls = SslStream::new(ssl, tcp)?;
    Pin::new(&mut tls)
        .connect()
        .await
        .context("the peer's certificate or TLS")?;
    let (sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(tls))
        .await
        .context("start HTTP")?;
    tokio::spawn(connection.with_upgrades());
    Ok(sender)
}

fn request(identity: &Identity, revision: &RevisionKey) -> Result<hyper::http::request::Builder> {
    Ok(Request::get(format!("{ROUTE}{revision}"))
        .header(HOST, &identity.server_name)
        .header(AUTHORIZATION, format!("Bearer {}", identity.token()?))
        .header(
            "x-snapshotd-authorization",
            format!("Bearer {}", identity.token()?),
        ))
}

fn refused(status: StatusCode) -> anyhow::Error {
    match status {
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            anyhow!("the peer's proxy turned this daemon's token down ({status})")
        }
        status => anyhow!("the peer answered {status}"),
    }
}

pub async fn inquire(
    peer: SocketAddr,
    identity: &Identity,
    revision: &RevisionKey,
) -> Result<Status> {
    let exchange = async {
        let mut sender = open(peer, identity).await?;
        let request = request(identity, revision)?.body(Empty::<Bytes>::new())?;
        let response = sender.send_request(request).await.context("ask")?;
        if response.status() != StatusCode::OK {
            return Err(refused(response.status()));
        }
        let body = response
            .into_body()
            .collect()
            .await
            .context("read the peer's answer")?
            .to_bytes();
        serde_json::from_slice(&body).context("parse the peer's answer")
    };
    timeout(identity.answer_timeout, exchange)
        .await
        .context("the peer took too long to answer")?
}

pub async fn ask<T: Send + 'static>(
    peer: SocketAddr,
    identity: &Identity,
    revision: &RevisionKey,
    work: impl FnOnce(Tunnel) -> Result<T> + Send + 'static,
) -> Result<Result<T, Refusal>> {
    let exchange = async {
        let mut sender = open(peer, identity).await?;
        let mut req = request(identity, revision)?
            .header(CONNECTION, "upgrade")
            .header(UPGRADE, PROTOCOL);
        if !identity.encrypt_transfer {
            req = req.header(ENCRYPT_HEADER, ENCRYPT_NONE);
        }
        let request = req.body(Empty::<Bytes>::new())?;
        let response = sender.send_request(request).await.context("ask")?;
        match response.status() {
            StatusCode::SWITCHING_PROTOCOLS => {}
            StatusCode::NOT_FOUND => return Ok(Err(Refusal::NoImage)),
            StatusCode::SERVICE_UNAVAILABLE => return Ok(Err(Refusal::Busy)),
            status => return Err(refused(status)),
        }
        let unencrypted = asks_no_encrypt(response.headers());
        if unencrypted {
            ensure!(
                !identity.encrypt_transfer,
                "peer refused transfer encryption while --peer-encrypt=true"
            );
        }
        let upgraded = hyper::upgrade::on(response)
            .await
            .context("upgrade the connection")?;
        let mut upgraded = TokioIo::new(upgraded);
        let key = if unencrypted {
            None
        } else {
            let mut key = [0; TransferKey::BYTES];
            upgraded
                .read_exact(&mut key)
                .await
                .context("read the transfer key")?;
            Some(TransferKey::from_bytes(key))
        };
        Ok(Ok((upgraded, key)))
    };
    let admitted = timeout(identity.answer_timeout, exchange)
        .await
        .context("the peer took too long to answer")??;
    match admitted {
        Ok((upgraded, key)) => carry(upgraded, key, work).await.map(Ok),
        Err(refusal) => Ok(Err(refusal)),
    }
}

/// Tie-breaker ordering for peer queries: deterministically rotates `peers` by
/// `own` IP so asking nodes do not all hit the same peer first. Topology and
/// free-lane ranking happen in `topology::nearest_first`.
pub fn ask_order(own: std::net::IpAddr, mut peers: Vec<SocketAddr>) -> Vec<SocketAddr> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    peers.sort();
    peers.dedup();
    if !peers.is_empty() {
        let mut hasher = DefaultHasher::new();
        own.hash(&mut hasher);
        let start = hasher.finish() as usize % peers.len();
        peers.rotate_left(start);
    }
    peers
}

pub fn host(name: &str) -> Result<&str> {
    let (host, port) = name
        .rsplit_once(':')
        .with_context(|| format!("{name:?} is not host:port"))?;
    port.parse::<u16>()
        .with_context(|| format!("the port of {name:?}"))?;
    ensure!(!host.is_empty(), "{name:?} names no host");
    Ok(host)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use anyhow::{Result, bail};
    use openssl::asn1::Asn1Time;
    use openssl::bn::BigNum;
    use openssl::hash::MessageDigest;
    use openssl::pkey::{PKey, Private};
    use openssl::ssl::{SslAcceptor, SslMethod};
    use openssl::x509::extension::{BasicConstraints, SubjectAlternativeName};
    use openssl::x509::{X509, X509NameBuilder};
    use tokio::net::{TcpListener, TcpStream};
    use tokio_openssl::SslStream;

    use crate::node::environment::tests::{environment, with_driver};
    use crate::node::manifest::{ImageId, NO_IMAGE_ID};
    use crate::store::RevisionKey;
    use crate::topology::Place;
    use crate::tunnel::{
        Holder, Identity, Refusal, Status, TlsMinVersion, Tunnel, Work, ask, ask_order, host,
        inquire, serve,
    };

    const NAME: &str = "snapshotd-peers.snapshotd.svc";

    struct Authority {
        key: PKey<Private>,
        certificate: X509,
    }

    fn certificate(name: &str, serial: u32, signer: Option<&Authority>) -> (PKey<Private>, X509) {
        let key = PKey::ec_gen("prime256v1").unwrap();
        let mut subject = X509NameBuilder::new().unwrap();
        subject.append_entry_by_text("CN", name).unwrap();
        let subject = subject.build();
        let mut builder = X509::builder().unwrap();
        builder.set_version(2).unwrap();
        let serial = BigNum::from_u32(serial).unwrap().to_asn1_integer().unwrap();
        builder.set_serial_number(&serial).unwrap();
        builder.set_subject_name(&subject).unwrap();
        builder.set_pubkey(&key).unwrap();
        builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        builder
            .set_not_after(&Asn1Time::days_from_now(1).unwrap())
            .unwrap();
        match signer {
            Some(authority) => {
                builder
                    .set_issuer_name(authority.certificate.subject_name())
                    .unwrap();
                let names = SubjectAlternativeName::new()
                    .dns(name)
                    .build(&builder.x509v3_context(Some(&authority.certificate), None))
                    .unwrap();
                builder.append_extension(names).unwrap();
                builder
                    .sign(&authority.key, MessageDigest::sha256())
                    .unwrap();
            }
            None => {
                builder.set_issuer_name(&subject).unwrap();
                builder
                    .append_extension(BasicConstraints::new().critical().ca().build().unwrap())
                    .unwrap();
                builder.sign(&key, MessageDigest::sha256()).unwrap();
            }
        }
        (key, builder.build())
    }

    fn authority(name: &str) -> Authority {
        let (key, certificate) = certificate(name, 1, None);
        Authority { key, certificate }
    }

    async fn tls_front(authority: &Authority, name: &str, upstream: SocketAddr) -> SocketAddr {
        let (key, certificate) = certificate(name, 2, Some(authority));
        let mut acceptor = SslAcceptor::mozilla_intermediate_v5(SslMethod::tls_server()).unwrap();
        acceptor.set_private_key(&key).unwrap();
        acceptor.set_certificate(&certificate).unwrap();
        let acceptor = Arc::new(acceptor.build());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                let acceptor = Arc::clone(&acceptor);
                tokio::spawn(async move {
                    let ssl = openssl::ssl::Ssl::new(acceptor.context()).unwrap();
                    let mut tls = SslStream::new(ssl, stream).unwrap();
                    if Pin::new(&mut tls).accept().await.is_err() {
                        return;
                    }
                    let mut upstream = TcpStream::connect(upstream).await.unwrap();
                    let _ = tokio::io::copy_bidirectional(&mut tls, &mut upstream).await;
                });
            }
        });
        address
    }

    struct Daemon {
        address: SocketAddr,
        admitted: Arc<AtomicUsize>,
    }

    /// Holds `serving/qwen/held`, is busy with `serving/qwen/busy`, and does
    /// `work` with whoever it admits.
    struct Fixture {
        work: fn(Tunnel) -> Result<()>,
        admitted: Arc<AtomicUsize>,
    }

    fn held_image() -> ImageId {
        "9b2e4f60-1c3d-4e5f-8a7b-6c5d4e3f2a10".parse().unwrap()
    }

    fn place() -> Place {
        let levels = ["rack".to_string()];
        Place::of(&levels, &[("rack".to_string(), "237".to_string())].into())
    }

    #[tonic::async_trait]
    impl Holder for Fixture {
        async fn authorize(
            &self,
            token: &str,
            revision: &RevisionKey,
        ) -> Result<(), hyper::StatusCode> {
            match token {
                "forbidden" => Err(hyper::StatusCode::FORBIDDEN),
                "unavailable" => Err(hyper::StatusCode::SERVICE_UNAVAILABLE),
                "invalid" => Err(hyper::StatusCode::UNAUTHORIZED),
                _ if revision.namespace() != "serving" => Err(hyper::StatusCode::FORBIDDEN),
                _ => Ok(()),
            }
        }
        fn status(&self, revision: &RevisionKey) -> Status {
            let name = revision.to_string();
            Status {
                held: name != "serving/qwen/other",
                free_lanes: usize::from(name == "serving/qwen/held"),
                place: place(),
                environment: (name == "serving/qwen/held").then(environment),
                image: (name == "serving/qwen/held").then(held_image),
            }
        }

        fn admit(&self, revision: &RevisionKey) -> Result<Work, Refusal> {
            match revision.to_string().as_str() {
                "serving/qwen/held" => {
                    self.admitted.fetch_add(1, Ordering::SeqCst);
                    Ok(Box::new(self.work))
                }
                "serving/qwen/busy" => Err(Refusal::Busy),
                _ => Err(Refusal::NoImage),
            }
        }
    }

    async fn holder(work: fn(Tunnel) -> Result<()>) -> Daemon {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let admitted = Arc::new(AtomicUsize::new(0));
        let fixture = Fixture {
            work,
            admitted: Arc::clone(&admitted),
        };
        tokio::spawn(serve(listener, Arc::new(fixture)));
        Daemon { address, admitted }
    }

    fn files(test: &str, authority: &Authority) -> Identity {
        let dir =
            std::env::temp_dir().join(format!("snapshotd-tunnel-{test}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (token_file, ca_file): (PathBuf, PathBuf) = (dir.join("token"), dir.join("ca.crt"));
        std::fs::write(&token_file, "a-service-account-token\n").unwrap();
        std::fs::write(&ca_file, authority.certificate.to_pem().unwrap()).unwrap();
        Identity {
            token_file,
            ca_file,
            server_name: NAME.to_string(),
            min_tls_version: TlsMinVersion::Tls13,
            tls_groups: None,
            encrypt_transfer: true,
            connect_timeout: Duration::from_secs(3),
            answer_timeout: Duration::from_secs(10),
        }
    }

    fn revision(name: &str) -> RevisionKey {
        name.parse().unwrap()
    }

    fn line(socket: &mut impl Read) -> String {
        let mut line = String::new();
        BufReader::new(socket).read_line(&mut line).unwrap();
        line
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn two_daemons_talk_both_ways_and_hold_one_key() {
        static HOLDER_KEY: std::sync::Mutex<Option<[u8; 32]>> = std::sync::Mutex::new(None);
        let ca = authority("peers");
        let daemon = holder(|mut tunnel| {
            *HOLDER_KEY.lock().unwrap() = Some(*tunnel.key.expect("transfer key").as_bytes());
            tunnel.socket.write_all(b"here it comes\n")?;
            if line(&mut tunnel.socket) != "got it\n" {
                bail!("the asker did not answer");
            }
            tunnel.socket.write_all(b"done\n")?;
            Ok(())
        })
        .await;
        let front = tls_front(&ca, NAME, daemon.address).await;
        let key = ask(
            front,
            &files("talk", &ca),
            &revision("serving/qwen/held"),
            |mut tunnel| {
                assert_eq!(line(&mut tunnel.socket), "here it comes\n");
                tunnel.socket.write_all(b"got it\n")?;
                assert_eq!(line(&mut tunnel.socket), "done\n");
                Ok(*tunnel.key.expect("transfer key").as_bytes())
            },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(Some(key), *HOLDER_KEY.lock().unwrap());
        assert_eq!(daemon.admitted.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_refusal_reaches_the_asker_and_no_work_runs() {
        let ca = authority("peers");
        let daemon = holder(|_| Ok(())).await;
        let front = tls_front(&ca, NAME, daemon.address).await;
        let identity = files("refusal", &ca);
        for (name, wanted) in [
            ("serving/qwen/busy", Refusal::Busy),
            ("serving/qwen/other", Refusal::NoImage),
        ] {
            let answer = ask(front, &identity, &revision(name), |_| -> Result<()> {
                panic!("work ran after a refusal")
            })
            .await
            .unwrap();
            assert_eq!(answer, Err(wanted), "{name}");
        }
        assert_eq!(daemon.admitted.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_peer_with_the_wrong_certificate_is_never_asked() {
        let (ca, other) = (authority("peers"), authority("someone else"));
        let daemon = holder(|_| Ok(())).await;
        let work = |_: Tunnel| -> Result<()> { panic!("work ran with an unverified peer") };
        let held = revision("serving/qwen/held");

        let unknown_signer = tls_front(&other, NAME, daemon.address).await;
        assert!(
            ask(unknown_signer, &files("signer", &ca), &held, work)
                .await
                .is_err()
        );

        let another_name = tls_front(&ca, "metrics.snapshotd.svc", daemon.address).await;
        assert!(
            ask(another_name, &files("name", &ca), &held, work)
                .await
                .is_err()
        );

        let mut no_authority = files("empty", &ca);
        std::fs::write(&no_authority.ca_file, "").unwrap();
        let front = tls_front(&ca, NAME, daemon.address).await;
        assert!(ask(front, &no_authority, &held, work).await.is_err());
        no_authority.ca_file = no_authority.token_file.with_file_name("missing");
        assert!(ask(front, &no_authority, &held, work).await.is_err());

        assert_eq!(daemon.admitted.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_daemon_without_a_token_does_not_ask() {
        let ca = authority("peers");
        let daemon = holder(|_| Ok(())).await;
        let front = tls_front(&ca, NAME, daemon.address).await;
        let identity = files("token", &ca);
        std::fs::write(&identity.token_file, "\n").unwrap();
        let asked = ask(front, &identity, &revision("serving/qwen/held"), |_| Ok(())).await;
        assert!(asked.is_err());
        assert_eq!(daemon.admitted.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn when_one_side_stops_the_other_sees_the_connection_close() {
        static SEEN: std::sync::Mutex<Option<mpsc::Sender<usize>>> = std::sync::Mutex::new(None);
        let (seen, closed) = mpsc::channel();
        *SEEN.lock().unwrap() = Some(seen);
        let ca = authority("peers");
        let daemon = holder(|mut tunnel| {
            let mut rest = Vec::new();
            let read = tunnel.socket.read_to_end(&mut rest)?;
            SEEN.lock().unwrap().as_ref().unwrap().send(read)?;
            Ok(())
        })
        .await;
        let front = tls_front(&ca, NAME, daemon.address).await;
        let failed = ask(
            front,
            &files("stop", &ca),
            &revision("serving/qwen/held"),
            |_| -> Result<()> { bail!("out of room") },
        )
        .await;
        assert!(format!("{:#}", failed.unwrap_err()).contains("out of room"));
        assert_eq!(closed.recv_timeout(Duration::from_secs(10)).unwrap(), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn only_a_get_of_a_checkpoint_path_is_answered() {
        let daemon = holder(|_| Ok(())).await;
        for (request, wanted) in [
            (
                "GET /v1/checkpoints/serving/qwen/held HTTP/1.1",
                "HTTP/1.1 200",
            ),
            (
                "POST /v1/checkpoints/serving/qwen/held HTTP/1.1",
                "HTTP/1.1 404",
            ),
            (
                "GET /v1/checkpoints/serving/../held HTTP/1.1",
                "HTTP/1.1 404",
            ),
            ("GET /metrics HTTP/1.1", "HTTP/1.1 404"),
        ] {
            let mut stream = std::net::TcpStream::connect(daemon.address).unwrap();
            write!(
                stream,
                "{request}\r\nHost: peer\r\nx-snapshotd-authorization: Bearer valid\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let status = line(&mut stream);
            assert!(status.starts_with(wanted), "{request}: {status}");
        }
        assert_eq!(daemon.admitted.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_daemon_says_what_it_holds_and_where_it_is_without_starting_work() {
        let (ca, other) = (authority("peers"), authority("someone else"));
        let daemon = holder(|_| panic!("work ran for a question")).await;
        let front = tls_front(&ca, NAME, daemon.address).await;
        let identity = files("inquire", &ca);
        for (name, held, free_lanes) in [
            ("serving/qwen/held", true, 1),
            ("serving/qwen/busy", true, 0),
            ("serving/qwen/other", false, 0),
        ] {
            let status = inquire(front, &identity, &revision(name)).await.unwrap();
            let wanted = Status {
                held,
                free_lanes,
                place: place(),
                environment: (name == "serving/qwen/held").then(environment),
                image: (name == "serving/qwen/held").then(held_image),
            };
            assert_eq!(status, wanted, "{name}");
        }
        let untrusted = tls_front(&other, NAME, daemon.address).await;
        let held = revision("serving/qwen/held");
        assert!(inquire(untrusted, &identity, &held).await.is_err());
        assert_eq!(daemon.admitted.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_status_from_a_daemon_without_environments_has_none() {
        let older = r#"{"held": true, "free_lanes": 2, "place": []}"#;
        let status: Status = serde_json::from_str(older).unwrap();
        assert!(status.held);
        assert_eq!(status.free_lanes, 2);
        assert_eq!(status.environment, None);
        assert_eq!(status.image, None);
    }

    #[test]
    fn a_peers_checkpoint_is_pulled_only_if_it_fits_and_was_not_condemned_here() {
        let held = Status {
            held: true,
            free_lanes: 1,
            place: place(),
            environment: Some(environment()),
            image: Some(held_image()),
        };
        let node = environment();
        let none = BTreeSet::new();
        assert_eq!(held.refusal(&node, &none), None);
        let elsewhere = BTreeSet::from([ImageId::draw()]);
        assert_eq!(
            held.refusal(&node, &elsewhere),
            None,
            "another condemned image does not matter"
        );
        let condemned = BTreeSet::from([ImageId::draw(), held_image()]);
        assert_eq!(
            held.refusal(&node, &condemned),
            Some(format!("this node condemned image {}", held_image()))
        );
        assert!(
            held.refusal(&with_driver("590.1"), &none)
                .is_some_and(|reason| reason.contains("NVIDIA driver")),
            "an environment mismatch comes first"
        );
        let unnamed = Status {
            image: None,
            ..held.clone()
        };
        assert_eq!(unnamed.refusal(&node, &none), Some(NO_IMAGE_ID.to_string()));
        let legacy = Status {
            environment: None,
            image: None,
            ..held
        };
        assert_eq!(
            legacy.refusal(&node, &none).as_deref(),
            Some("it records no environment")
        );
    }

    #[test]
    fn a_status_carries_its_image_id_as_text() {
        let status = Status {
            held: true,
            free_lanes: 0,
            place: place(),
            environment: None,
            image: Some(held_image()),
        };
        let json = serde_json::to_value(&status).unwrap();
        assert_eq!(json["image"], held_image().to_string());
        assert_eq!(serde_json::from_value::<Status>(json).unwrap(), status);
    }

    #[test]
    fn askers_start_with_different_peers_and_each_asks_every_peer() {
        let peers: Vec<SocketAddr> = (1..=8)
            .map(|n| format!("10.0.0.{n}:8443").parse().unwrap())
            .collect();
        let mut firsts = std::collections::HashSet::new();
        for asker in 1..=32 {
            let own = format!("10.0.1.{asker}").parse().unwrap();
            let mut shuffled = peers.clone();
            shuffled.reverse();
            shuffled.push(peers[0]);
            let order = ask_order(own, shuffled);
            assert_eq!(order, ask_order(own, peers.clone()));
            firsts.insert(order[0]);
            let mut sorted = order;
            sorted.sort();
            assert_eq!(sorted, peers);
        }
        assert!(
            firsts.len() >= 4,
            "32 askers started at {} peers",
            firsts.len()
        );
        assert!(ask_order("10.0.1.1".parse().unwrap(), Vec::new()).is_empty());
    }

    #[test]
    fn the_peer_name_is_the_host_of_the_peers_address() {
        assert_eq!(host("snapshotd-peers.snapshotd.svc:8443").unwrap(), NAME);
        for name in ["snapshotd-peers", ":8443", "snapshotd-peers:https", ""] {
            assert!(host(name).is_err(), "{name:?}");
        }
    }

    #[tokio::test]
    async fn peer_tls_requires_tls13_and_prefers_pq_with_fips_fallback() {
        use openssl::ssl::SslVersion;

        let ca = authority("snapshotd-peers-ca");
        let daemon = holder(|_| Ok(())).await;
        let id = files("pq-tls", &ca);
        let held = revision("serving/qwen/held");

        // A TLS 1.2-only server is refused by default (TLS 1.3), but accepted when
        // min_tls_version is explicitly lowered to 1.2.
        let (key, cert) = certificate(NAME, 2, Some(&ca));
        let mut tls12 = SslAcceptor::mozilla_intermediate_v5(SslMethod::tls_server()).unwrap();
        tls12.set_private_key(&key).unwrap();
        tls12.set_certificate(&cert).unwrap();
        tls12
            .set_max_proto_version(Some(SslVersion::TLS1_2))
            .unwrap();
        let tls12 = Arc::new(tls12.build());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tls12_addr = listener.local_addr().unwrap();
        let upstream = daemon.address;
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let tls12 = Arc::clone(&tls12);
                tokio::spawn(async move {
                    let ssl = openssl::ssl::Ssl::new(tls12.context()).unwrap();
                    let mut tls = SslStream::new(ssl, stream).unwrap();
                    if Pin::new(&mut tls).accept().await.is_ok() {
                        let mut up = TcpStream::connect(upstream).await.unwrap();
                        let _ = tokio::io::copy_bidirectional(&mut tls, &mut up).await;
                    }
                });
            }
        });
        assert!(inquire(tls12_addr, &id, &held).await.is_err());
        let mut id12 = files("pq-tls-12", &ca);
        id12.min_tls_version = TlsMinVersion::Tls12;
        assert!(inquire(tls12_addr, &id12, &held).await.unwrap().held);

        // A classical FIPS P-384 TLS 1.3 server must still work via fallback.
        let (key, cert) = certificate(NAME, 3, Some(&ca));
        let mut classical = SslAcceptor::mozilla_intermediate_v5(SslMethod::tls_server()).unwrap();
        classical.set_private_key(&key).unwrap();
        classical.set_certificate(&cert).unwrap();
        classical
            .set_min_proto_version(Some(SslVersion::TLS1_3))
            .unwrap();
        classical.set_groups_list("secp384r1").unwrap();
        let classical = Arc::new(classical.build());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let classical_addr = listener.local_addr().unwrap();
        let upstream = daemon.address;
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let classical = Arc::clone(&classical);
                tokio::spawn(async move {
                    let ssl = openssl::ssl::Ssl::new(classical.context()).unwrap();
                    let mut tls = SslStream::new(ssl, stream).unwrap();
                    if Pin::new(&mut tls).accept().await.is_ok() {
                        let mut up = TcpStream::connect(upstream).await.unwrap();
                        let _ = tokio::io::copy_bidirectional(&mut tls, &mut up).await;
                    }
                });
            }
        });
        assert!(inquire(classical_addr, &id, &held).await.unwrap().held);

        // When OpenSSL supports ML-KEM, a PQ-capable server must succeed with SecP256r1MLKEM768.
        let (key, cert) = certificate(NAME, 4, Some(&ca));
        let mut pq = SslAcceptor::mozilla_intermediate_v5(SslMethod::tls_server()).unwrap();
        pq.set_private_key(&key).unwrap();
        pq.set_certificate(&cert).unwrap();
        pq.set_min_proto_version(Some(SslVersion::TLS1_3)).unwrap();
        if pq.set_groups_list("SecP256r1MLKEM768").is_ok() {
            let pq = Arc::new(pq.build());
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let pq_addr = listener.local_addr().unwrap();
            let upstream = daemon.address;
            tokio::spawn(async move {
                if let Ok((stream, _)) = listener.accept().await {
                    let ssl = openssl::ssl::Ssl::new(pq.context()).unwrap();
                    let mut tls = SslStream::new(ssl, stream).unwrap();
                    if Pin::new(&mut tls).accept().await.is_ok() {
                        let mut up = TcpStream::connect(upstream).await.unwrap();
                        let _ = tokio::io::copy_bidirectional(&mut tls, &mut up).await;
                    }
                }
            });
            assert!(inquire(pq_addr, &id, &held).await.unwrap().held);
        }

        // An explicit tls_groups override is honored, and invalid group names fail loudly.
        let mut custom = files("pq-tls-custom", &ca);
        custom.tls_groups = Some("secp384r1".to_string());
        assert!(inquire(classical_addr, &custom, &held).await.unwrap().held);
        custom.tls_groups = Some("NotARealGroup".to_string());
        assert!(inquire(classical_addr, &custom, &held).await.is_err());
    }

    #[tokio::test]
    async fn a_transfer_timeout_closes_the_socket_held_by_a_blocking_worker() {
        let (remote, _silent) = tokio::io::duplex(64);
        let (done, observed) = tokio::sync::oneshot::channel();
        let result = super::carry_within(
            remote,
            Some(crate::encrypt::TransferKey::from_bytes([7; 32])),
            move |mut tunnel| {
                let mut byte = [0];
                let result = std::io::Read::read(&mut tunnel.socket, &mut byte);
                let _ = done.send(result.is_err() || matches!(result, Ok(0)));
                Ok(())
            },
            Duration::from_millis(50),
        )
        .await;
        assert!(format!("{:#}", result.unwrap_err()).contains("timed out"));
        assert!(
            tokio::time::timeout(Duration::from_secs(2), observed)
                .await
                .unwrap()
                .unwrap()
        );
    }

    #[tokio::test]
    async fn cancelling_a_transfer_wakes_its_blocking_worker() {
        let (remote, _silent) = tokio::io::duplex(64);
        let (started, running) = tokio::sync::oneshot::channel();
        let (done, observed) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(super::carry(
            remote,
            Some(crate::encrypt::TransferKey::from_bytes([7; 32])),
            move |mut tunnel| {
                let _ = started.send(());
                let mut byte = [0];
                let result = std::io::Read::read(&mut tunnel.socket, &mut byte);
                let _ = done.send(result.is_err() || matches!(result, Ok(0)));
                Ok(())
            },
        ));
        running.await.unwrap();
        task.abort();
        let _ = task.await;
        assert!(
            tokio::time::timeout(Duration::from_secs(2), observed)
                .await
                .unwrap()
                .unwrap()
        );
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn denied_or_unavailable_authorization_never_exposes_status_or_admits_work() {
        let daemon = holder(|_| panic!("unauthorized transfer")).await;
        for upgrade in [false, true] {
            for (token, namespace, expected) in [
                ("", "serving", "401"),
                ("invalid", "serving", "401"),
                ("forbidden", "serving", "403"),
                ("valid", "other", "403"),
                ("unavailable", "serving", "503"),
            ] {
                let mut stream = std::net::TcpStream::connect(daemon.address).unwrap();
                let authorization = if token.is_empty() {
                    String::new()
                } else {
                    format!("x-snapshotd-authorization: Bearer {token}\r\n")
                };
                let connection = if upgrade {
                    "Connection: upgrade\r\nUpgrade: snapshotd-transfer/1\r\n"
                } else {
                    "Connection: close\r\n"
                };
                write!(stream, "GET /v1/checkpoints/{namespace}/qwen/held HTTP/1.1\r\nHost: peer\r\n{authorization}{connection}\r\n").unwrap();
                assert!(line(&mut stream).starts_with(&format!("HTTP/1.1 {expected}")));
            }
        }
        assert_eq!(daemon.admitted.load(Ordering::SeqCst), 0);
    }
}
