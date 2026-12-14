//! Checkpoints between the daemons of different nodes: answer a peer that
//! asks for a revision this node holds, and ask peers for one it lacks.
//!
//! ```text
//! pull:  resolve the peers ─► ask each what it holds, at once ─► nearest holder first
//!        ─► take a lane ─► upgrade and receive ─► publish
//! ```
use std::collections::BTreeSet;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, ensure};
use k8s_openapi::api::core::v1::Node;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tokio::time::{Instant, sleep};
use tracing::{debug, info, warn};

use crate::encrypt::{self, StoreKey};
use crate::lanes::Lanes;
use crate::metrics::{Direction, Metrics, PeerOutcome};
use crate::node::environment::Environment;
use crate::node::manifest::{ImageId, Manifest};
use crate::store::{
    ActiveRevision, Attestation, Class, Classes, Reservation, RevisionKey, RevisionStore,
    directory_bytes,
};
use crate::topology::{Candidate, Place, nearest_first};
use crate::transfer::{self, Endpoint, Pool};
use crate::tunnel::{self, Holder, Identity, Refusal, Status, TlsMinVersion, Tunnel, Work};

const BUSY_RETRY: Duration = Duration::from_secs(2);

#[derive(clap::Args)]
#[group(id = "peer-options")]
pub struct Args {
    /// Name and port that resolve to the kube-rbac-proxy of every node's
    /// daemon. Without it, checkpoints stay on the node that took them.
    #[arg(long, env = "SNAPSHOTD_PEERS", requires_all = ["own_ip", "peer_ca_file"])]
    peers: Option<String>,
    /// Where this daemon answers its own kube-rbac-proxy.
    #[arg(long, env = "SNAPSHOTD_PEER_LISTEN", default_value = "127.0.0.1:7700")]
    peer_listen: SocketAddr,
    /// This daemon's address, left out of the peers.
    #[arg(long, env = "SNAPSHOTD_OWN_IP")]
    own_ip: Option<IpAddr>,
    /// The ServiceAccount token this daemon shows its peers.
    #[arg(
        long,
        env = "SNAPSHOTD_PEER_TOKEN_FILE",
        default_value = "/var/run/secrets/snapshotd/peers/token"
    )]
    peer_token_file: PathBuf,
    /// The authority that signs the certificate of the peers' proxies.
    #[arg(long, env = "SNAPSHOTD_PEER_CA_FILE")]
    peer_ca_file: Option<PathBuf>,
    /// Minimum TLS protocol version for peer control connections (`1.3` or `1.2`).
    #[arg(
        long,
        env = "SNAPSHOTD_PEER_TLS_MIN_VERSION",
        value_enum,
        default_value_t = TlsMinVersion::Tls13
    )]
    peer_tls_min_version: TlsMinVersion,
    /// OpenSSL TLS 1.3 key-exchange groups for peer connections (colon-separated).
    /// Defaults to FIPS-approved ML-KEM hybrids when OpenSSL FIPS mode is enabled,
    /// or adds X25519MLKEM768 otherwise.
    #[arg(long, env = "SNAPSHOTD_PEER_TLS_GROUPS")]
    peer_tls_groups: Option<String>,
    /// Encrypt checkpoint chunks in transit over NIXL/UCX with per-transfer
    /// AES-256-GCM. Set `--peer-encrypt=false` on both peers to send chunks in
    /// plaintext (control plane still uses TLS).
    #[arg(
        long,
        env = "SNAPSHOTD_PEER_ENCRYPT",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    peer_encrypt: bool,
    /// Seconds a peer may take to accept a connection.
    #[arg(long, env = "SNAPSHOTD_PEER_CONNECT_TIMEOUT_S", default_value_t = 3)]
    peer_connect_timeout_s: u64,
    /// Seconds a peer may take to answer a request.
    #[arg(long, env = "SNAPSHOTD_PEER_ANSWER_TIMEOUT_S", default_value_t = 10)]
    peer_answer_timeout_s: u64,
    /// Seconds to keep asking while the peers that hold a checkpoint are
    /// busy sending it.
    #[arg(long, env = "SNAPSHOTD_PEER_BUSY_TIMEOUT_S", default_value_t = 300)]
    peer_busy_timeout_s: u64,
    /// Transfers this daemon takes part in at once, sending or receiving.
    /// The pool's slots are split between them.
    #[arg(long, env = "SNAPSHOTD_TRANSFER_LANES", default_value_t = 2)]
    transfer_lanes: usize,
    /// Node labels that say where a node is, widest domain first, as in a
    /// Kueue Topology. A checkpoint is pulled from the holder that shares
    /// the most levels with this node. Needs --node-name.
    #[arg(
        long,
        env = "SNAPSHOTD_TOPOLOGY_LEVELS",
        value_delimiter = ',',
        requires = "node_name"
    )]
    topology_levels: Vec<String>,
    /// The node this daemon runs on.
    #[arg(long, env = "SNAPSHOTD_NODE_NAME")]
    node_name: Option<String>,
    /// Auto-select active InfiniBand HCA ports (plus pod netdevs for TCP
    /// fallback) in `UCX_NET_DEVICES` when that variable is unset.
    #[arg(
        long,
        env = "SNAPSHOTD_AUTO_IB_DEVICES",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    auto_ib_devices: bool,
    #[command(flatten)]
    pool: Pool,
}

/// Auto-configure `UCX_NET_DEVICES` for peer transfers when enabled.
///
/// # Safety
/// Must be called on the main thread before spawning worker threads.
pub unsafe fn configure_ucx_devices(args: &Args) {
    if args.peers.is_some() {
        // SAFETY: caller guarantees single-threaded startup before worker threads exist.
        unsafe { crate::ib::configure_ucx_net_devices(args.auto_ib_devices) };
    }
}

/// This node's value for each of `levels`, read from its labels.
async fn place_of(node: &str, levels: &[String]) -> Result<Place> {
    let client = kube::Client::try_default()
        .await
        .context("reach the Kubernetes API")?;
    let labels = kube::Api::<Node>::all(client)
        .get(node)
        .await
        .with_context(|| format!("read node {node}"))?
        .metadata
        .labels
        .unwrap_or_default();
    Ok(Place::of(levels, &labels))
}

pub struct Peers {
    api: kube::Client,
    name: String,
    own_ip: IpAddr,
    identity: Identity,
    encrypt_transfers: bool,
    busy_timeout: Duration,
    place: Place,
    classes: Classes,
    environment: Environment,
    store_key: Option<Arc<StoreKey>>,
    metrics: Arc<Metrics>,
    /// One lane for each transfer this daemon can take part in at once,
    /// sending or receiving, each with its share of the registered pool.
    transfers: Lanes<Endpoint>,
    /// A permit for each lane. A pull takes one before it asks, so a lane
    /// is free for what the peer sends back.
    turns: Arc<Semaphore>,
}

impl Peers {
    pub async fn start(
        args: &Args,
        classes: Classes,
        environment: Environment,
        store_key: Option<Arc<StoreKey>>,
        metrics: Arc<Metrics>,
    ) -> Result<Option<Arc<Self>>> {
        let (Some(name), Some(own_ip), Some(ca_file)) =
            (&args.peers, args.own_ip, &args.peer_ca_file)
        else {
            return Ok(None);
        };
        let lanes = args.transfer_lanes;
        ensure!(lanes > 0, "--transfer-lanes must be at least 1");
        metrics.set_peer_lanes_total(lanes);
        let pool = Pool {
            slots: (args.pool.slots / lanes).max(1),
            slot_mib: args.pool.slot_mib,
        };
        let agent = format!("snapshotd-{own_ip}-{}", std::process::id());
        let place = match &args.node_name {
            Some(node) if !args.topology_levels.is_empty() => {
                place_of(node, &args.topology_levels).await?
            }
            _ => Place::default(),
        };
        let init_metrics = Arc::clone(&metrics);
        anyhow::ensure!(
            args.peer_listen.ip().is_loopback(),
            "peer backend must listen on loopback behind the TLS proxy"
        );
        let peers = Arc::new(Self {
            api: kube::Client::try_default()
                .await
                .context("peer authorization requires Kubernetes API credentials")?,
            name: name.clone(),
            own_ip,
            identity: Identity {
                token_file: args.peer_token_file.clone(),
                ca_file: ca_file.clone(),
                server_name: tunnel::host(name)?.to_string(),
                min_tls_version: args.peer_tls_min_version,
                tls_groups: args.peer_tls_groups.clone(),
                encrypt_transfer: args.peer_encrypt,
                connect_timeout: Duration::from_secs(args.peer_connect_timeout_s),
                answer_timeout: Duration::from_secs(args.peer_answer_timeout_s),
            },
            encrypt_transfers: args.peer_encrypt,
            busy_timeout: Duration::from_secs(args.peer_busy_timeout_s),
            place,
            classes,
            environment,
            store_key,
            metrics,
            transfers: Lanes::start_warm(lanes, move |lane| {
                let started = std::time::Instant::now();
                // Keep small pages for daemon peer lanes: MADV_HUGEPAGE +
                // MADV_POPULATE_WRITE triggers synchronous kernel THP
                // compaction on busy/fragmented GPU nodes (observed >100s
                // stalls holding mmap_lock during daemon startup).
                let endpoint = Endpoint::new(&format!("{agent}-{lane}"), pool, false)?;
                init_metrics.peer_lane_initialized(started.elapsed());
                Ok(endpoint)
            })?,
            turns: Arc::new(Semaphore::new(lanes)),
        });
        let listener = TcpListener::bind(args.peer_listen)
            .await
            .with_context(|| format!("listen on {}", args.peer_listen))?;
        info!(
            address = %args.peer_listen,
            name = %name,
            place = %peers.place,
            "answering peers"
        );
        tokio::spawn(tunnel::serve(listener, Arc::clone(&peers)));
        Ok(Some(peers))
    }
}

fn transferable(manifest: &Manifest, revision: &RevisionKey) -> bool {
    manifest.attestation.as_ref().is_some_and(|identity| {
        identity.namespace == revision.namespace()
            && identity.revision == revision.to_string()
            && identity
                .fingerprint
                .as_ref()
                .is_some_and(|fingerprint| fingerprint.valid())
    })
}

#[tonic::async_trait]
impl Holder for Peers {
    async fn authorize(
        &self,
        token: &str,
        revision: &RevisionKey,
    ) -> Result<(), hyper::StatusCode> {
        use crate::access::{self, AccessError};
        let outcome = async {
            let subject = access::authenticate(&self.api, token, "snapshotd-peers").await?;
            access::require(&self.api, &subject, access::permission(revision.namespace(), "checkpoints", Some("transfer"), Some(revision.workload().name()), "get")).await?;
            tracing::debug!(caller = %subject.user, %revision, "authorized peer checkpoint request");
            Ok::<_, AccessError>(())
        }.await;
        outcome.map_err(|error| {
            tracing::warn!(security = "peer-access-denied", %revision, %error, "peer checkpoint request refused");
            match error { AccessError::Authentication(_) => hyper::StatusCode::UNAUTHORIZED,
                AccessError::Forbidden => hyper::StatusCode::FORBIDDEN, _ => hyper::StatusCode::SERVICE_UNAVAILABLE }
        })
    }
    fn status(&self, revision: &RevisionKey) -> Status {
        let image = self.classes.image_of(revision);
        let manifest = image.as_deref().and_then(|image| match Manifest::load(image) {
            Ok(manifest) if transferable(&manifest, revision) => Some(manifest),
            Ok(_) => None,
            Err(error) => {
                debug!(%revision, error = %format_args!("{error:#}"), "the held manifest is unreadable");
                None
            }
        });
        let held = manifest.is_some();
        let (environment, id) = manifest
            .map(|manifest| (manifest.environment, manifest.image))
            .unwrap_or_default();
        Status {
            held,
            free_lanes: self.turns.available_permits(),
            place: self.place.clone(),
            environment,
            image: id,
        }
    }

    fn encrypt_transfers(&self) -> bool {
        self.encrypt_transfers
    }

    fn admit(&self, revision: &RevisionKey) -> Result<Work, Refusal> {
        let image = self.classes.image_of(revision).ok_or_else(|| {
            self.metrics
                .peer_transfer(Direction::Send, PeerOutcome::NoImage, 0);
            Refusal::NoImage
        })?;
        let active = ActiveRevision::pin(image.parent().ok_or(Refusal::NoImage)?)
            .map_err(|_| Refusal::Busy)?;
        let manifest = Manifest::load(&image).map_err(|_| Refusal::NoImage)?;
        if !transferable(&manifest, revision) {
            return Err(Refusal::NoImage);
        }
        let sealed = manifest.encryption_key_id.is_some();
        let turn = Arc::clone(&self.turns).try_acquire_owned().map_err(|_| {
            self.metrics
                .peer_transfer(Direction::Send, PeerOutcome::Busy, 0);
            Refusal::Busy
        })?;
        let (revision, transfers, metrics, store_key) = (
            revision.clone(),
            self.transfers.clone(),
            Arc::clone(&self.metrics),
            if sealed { self.store_key.clone() } else { None },
        );
        Ok(Box::new(move |tunnel: Tunnel| {
            let _active = active;
            let _turn = turn;
            let _busy = metrics.peer_lane_busy();
            let start = std::time::Instant::now();
            let sent = image.clone();
            let outcome = transfers.run(move |endpoint| {
                let Tunnel { socket, key } = tunnel;
                transfer::send_over(
                    socket,
                    &sent,
                    endpoint,
                    key.as_ref(),
                    store_key.as_deref(),
                    None,
                )
                .map(drop)
            });
            if let Err(error) = outcome {
                metrics.peer_transfer(Direction::Send, PeerOutcome::Failed, 0);
                return Err(error);
            }
            let bytes = directory_bytes(&image);
            metrics.peer_transfer(Direction::Send, PeerOutcome::Ok, bytes);
            let (seconds, bytes_f) = (start.elapsed().as_secs_f64(), bytes as f64);
            info!(
                %revision,
                seconds = %format_args!("{seconds:.2}"),
                gb = %format_args!("{:.1}", bytes_f / 1e9),
                gbit_per_s = %format_args!("{:.1}", bytes_f * 8.0 / 1e9 / seconds),
                "sent a checkpoint to a peer"
            );
            Ok(())
        }))
    }
}

impl Peers {
    async fn addresses(&self) -> Vec<SocketAddr> {
        match tokio::net::lookup_host(&self.name).await {
            Ok(addresses) => tunnel::ask_order(
                self.own_ip,
                addresses.filter(|a| a.ip() != self.own_ip).collect(),
            ),
            Err(error) => {
                debug!(name = %self.name, %error, "the peer name does not resolve");
                Vec::new()
            }
        }
    }

    /// The peers that hold a checkpoint of `revision` this node can take,
    /// the nearest first.
    async fn holders(
        self: &Arc<Self>,
        revision: &RevisionKey,
        condemned: &BTreeSet<ImageId>,
    ) -> Vec<Candidate> {
        let addresses = self.addresses().await;
        let mut asked = JoinSet::new();
        for peer in addresses.iter().copied() {
            let (peers, revision) = (Arc::clone(self), revision.clone());
            asked.spawn(async move {
                (
                    peer,
                    tunnel::inquire(peer, &peers.identity, &revision).await,
                )
            });
        }
        let mut holding = Vec::new();
        while let Some(answer) = asked.join_next().await {
            match answer {
                Ok((address, Ok(status))) if status.held => {
                    match status.refusal(&self.environment, condemned) {
                        None => holding.push(Candidate {
                            address,
                            place: status.place,
                            free_lanes: status.free_lanes,
                        }),
                        Some(reason) => {
                            debug!(peer = %address, reason, "the peer's checkpoint cannot be restored here")
                        }
                    }
                }
                Ok((peer, Ok(_))) => debug!(%peer, "the peer has no checkpoint of it"),
                Ok((peer, Err(error))) => {
                    debug!(%peer, error = %format_args!("{error:#}"), "the peer did not answer")
                }
                Err(error) => debug!(%error, "asking a peer was cut short"),
            }
        }
        holding.sort_by_key(|candidate| addresses.iter().position(|a| *a == candidate.address));
        nearest_first(&self.place, holding)
    }

    /// Returns the peer the checkpoint came from, if any had one other
    /// than those in `condemned`.
    pub async fn pull(
        self: &Arc<Self>,
        class_name: &str,
        class: &Class,
        store: &RevisionStore,
        condemned: &BTreeSet<ImageId>,
        expected: &Attestation,
        reservation: &Arc<Reservation>,
    ) -> Result<Option<SocketAddr>> {
        let revision = store.revision();
        let deadline = Instant::now() + self.busy_timeout;
        loop {
            let holders = self.holders(revision, condemned).await;
            let mut busy = None;
            {
                let _turn = self
                    .turns
                    .acquire()
                    .await
                    .map_err(|_| anyhow!("the transfer turn is closed"))?;
                for holder in holders {
                    let peer = holder.address;
                    store.clear_staging()?;
                    let staging = store.staging_dir().to_path_buf();
                    let transfers = self.transfers.clone();
                    let metrics = Arc::clone(&self.metrics);
                    let max_bytes = Some(reservation.bytes());
                    let keep_reservation = Arc::clone(reservation);
                    let receive = move |tunnel: Tunnel| {
                        let _busy = metrics.peer_lane_busy();
                        transfers.run(move |endpoint| {
                            let _reservation = keep_reservation;
                            let Tunnel { socket, key } = tunnel;
                            transfer::receive_over(
                                socket,
                                &staging,
                                transfer::ReceiveOptions {
                                    direct: true,
                                    max_bytes,
                                    endpoint: Some(endpoint),
                                    key: key.as_ref(),
                                    ..Default::default()
                                },
                            )
                            .map(drop)
                        })
                    };
                    info!(
                        %peer,
                        place = %holder.place,
                        shared_levels = self.place.shared_levels(&holder.place),
                        of = self.place.levels(),
                        "asking a peer that has it"
                    );
                    match tunnel::ask(peer, &self.identity, revision, receive).await {
                        Ok(Ok(())) => {
                            let refusal = match Manifest::load(store.staging_dir()) {
                                Ok(manifest) => manifest.identity_refusal(expected),
                                Err(error) => {
                                    Some(format!("cannot verify peer checkpoint: {error:#}"))
                                }
                            };
                            if let Some(reason) = refusal {
                                warn!(security = "foreign-checkpoint", %peer, %reason, "discarded peer checkpoint");
                                store.clear_staging()?;
                                self.metrics.peer_transfer(
                                    Direction::Receive,
                                    PeerOutcome::Failed,
                                    0,
                                );
                                continue;
                            }
                            let staging = store.staging_dir().to_path_buf();
                            let store_key = self.store_key.clone();
                            let prepared = tokio::task::spawn_blocking(move || -> Result<()> {
                                let mut manifest = Manifest::load(&staging)?;
                                match store_key {
                                    Some(key) => {
                                        encrypt::seal_dir(&staging, &key)?;
                                        manifest.encryption_key_id = Some(key.key_id().to_string());
                                        manifest.save(&staging)?;
                                    }
                                    None if manifest.encryption_key_id.is_some() => {
                                        manifest.encryption_key_id = None;
                                        manifest.save(&staging)?;
                                    }
                                    None => {}
                                }
                                Ok(())
                            })
                            .await
                            .context("prepare pulled checkpoint panicked")?;
                            if let Err(error) = prepared {
                                self.metrics.peer_transfer(
                                    Direction::Receive,
                                    PeerOutcome::Failed,
                                    0,
                                );
                                warn!(%peer, error = %format_args!("{error:#}"), "could not seal pulled checkpoint");
                                continue;
                            }
                            let class_owned = class.clone();
                            let rev_owned = revision.clone();
                            let checked = tokio::task::spawn_blocking(move || {
                                class_owned.check_publish(&rev_owned)
                            })
                            .await
                            .context("check store quota for pulled checkpoint panicked")?;
                            match checked {
                                Ok((Ok(()), evicted)) => {
                                    for eviction in &evicted {
                                        info!(
                                            class = class_name,
                                            revision = %eviction.revision,
                                            reason = ?eviction.reason,
                                            bytes = eviction.bytes,
                                            "evicted a least-recently-used revision for pulled checkpoint"
                                        );
                                        self.metrics.evicted(
                                            class_name,
                                            eviction.reason,
                                            1,
                                            eviction.bytes,
                                        );
                                    }
                                }
                                Ok((Err(error), evicted)) => {
                                    for eviction in &evicted {
                                        self.metrics.evicted(
                                            class_name,
                                            eviction.reason,
                                            1,
                                            eviction.bytes,
                                        );
                                    }
                                    self.metrics.quota_refused(class_name, revision.namespace());
                                    self.metrics.peer_transfer(
                                        Direction::Receive,
                                        PeerOutcome::Failed,
                                        0,
                                    );
                                    warn!(
                                        %peer,
                                        class = class_name,
                                        %revision,
                                        error = %format_args!("{error:#}"),
                                        "dropped pulled checkpoint: exceeds store quota"
                                    );
                                    store.clear_staging()?;
                                    return Ok(None);
                                }
                                Err(error) => {
                                    self.metrics.quota_refused(class_name, revision.namespace());
                                    self.metrics.peer_transfer(
                                        Direction::Receive,
                                        PeerOutcome::Failed,
                                        0,
                                    );
                                    warn!(
                                        %peer,
                                        class = class_name,
                                        %revision,
                                        error = %format_args!("{error:#}"),
                                        "could not verify store quota for pulled checkpoint"
                                    );
                                    store.clear_staging()?;
                                    return Ok(None);
                                }
                            }
                            reservation.check(store.staging_dir())?;
                            match store.publish_pulled(&self.environment, condemned)? {
                                None => {
                                    let bytes = directory_bytes(&store.image_dir());
                                    self.metrics.peer_transfer(
                                        Direction::Receive,
                                        PeerOutcome::Ok,
                                        bytes,
                                    );
                                    return Ok(Some(peer));
                                }
                                Some(reason) => {
                                    self.metrics.peer_transfer(
                                        Direction::Receive,
                                        PeerOutcome::Failed,
                                        0,
                                    );
                                    warn!(%peer, reason, "dropped the checkpoint pulled from a peer")
                                }
                            }
                        }
                        Ok(Err(Refusal::Busy)) => {
                            self.metrics
                                .peer_transfer(Direction::Receive, PeerOutcome::Busy, 0);
                            busy = Some(peer);
                        }
                        Ok(Err(Refusal::NoImage)) => {
                            self.metrics
                                .peer_transfer(Direction::Receive, PeerOutcome::NoImage, 0);
                            debug!(%peer, "the peer no longer has it")
                        }
                        Err(error) => {
                            self.metrics
                                .peer_transfer(Direction::Receive, PeerOutcome::Failed, 0);
                            warn!(%peer, error = %format_args!("{error:#}"), "pull failed")
                        }
                    }
                }
                store.clear_staging()?;
            }
            let Some(peer) = busy else {
                return Ok(None);
            };
            if Instant::now() >= deadline {
                return Ok(None);
            }
            sleep(if self.own_ip < peer.ip() {
                BUSY_RETRY
            } else {
                BUSY_RETRY * 3
            })
            .await;
        }
    }
}
