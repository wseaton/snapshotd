//! The node daemon. For every opted-in pod that starts on this node it
//! either restores the pod's revision from a checkpoint, or lets the server
//! cold boot, checkpoints it once and restores it from that.
//!
//! ```text
//! CRI ──► new pod ──► shim.sock ──► plan
//!           restore: the node's checkpoint, or one pulled from a peer ──► serving
//!           cold boot, checkpoint, restore ─────────────────────────────► serving
//!           remove a checkpoint from another environment,
//!             then cold boot, checkpoint, restore ──────────────────────► serving
//!           cold boot (no room, or it failed here before) ──────────────► serving
//!
//! restore fails ─► record it against the image ─► cold boot
//!   K pods in a row ─► condemn: remove the image, keep the evidence
//!                      ─► the next pod pulls another image or captures one
//! ```
mod criu;
pub mod environment;
pub mod fingerprint;
mod layout;
pub mod manifest;
mod pod;
mod process;
mod report;
mod shim;
pub mod step;

use std::collections::HashMap;
use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, ensure};
use tokio::task::JoinHandle;
use tokio::time::{Instant, sleep};
use tracing::{Instrument, debug, error, info, info_span, warn};

use crate::access::{self, Verdict};
use crate::cuda::Gpu;
use crate::encrypt::{self, StoreKey};
use crate::metrics::{self, How, InFlightState, Metrics, Step};
use crate::node::environment::Environment;
use crate::node::manifest::{ImageId, Manifest, NO_IMAGE_ID, Refusal};
use crate::node::pod::{CaptureIdentity, Pod};
use crate::node::process::{HostPid, PodPid};
use crate::node::report::{seconds, short_id};
use crate::node::shim::ShimClient;
use crate::node::step::StepFailed;
#[cfg(feature = "nixl")]
use crate::peer::{self, Peers};
use crate::platform::{ContainerRuntime, Platform, Sandbox};
#[cfg(feature = "nixl")]
use crate::store::Reservation;
#[cfg(feature = "nixl")]
use crate::store::directory_bytes;
use crate::store::{Attestation, Budgets, within_budget};
use crate::store::{
    Class, Classes, CondemnAfter, DEFAULT_CLASS, Eviction, RevisionKey, RevisionStore, Workload,
};
use crate::timeslice;
use crate::vllm::{Control, Endpoint, Lifecycle, Transport};

#[derive(clap::Args)]
pub struct Args {
    /// Workload platform. Podman uses a rootful local Unix API and local policy.
    #[arg(
        long,
        env = "SNAPSHOTD_PLATFORM",
        value_enum,
        default_value = "kubernetes"
    )]
    platform: crate::platform::Backend,
    /// Rootful Podman API socket (used only with --platform podman).
    #[arg(
        long,
        env = "SNAPSHOTD_PODMAN_SOCKET",
        default_value = "/run/podman/podman.sock"
    )]
    podman_socket: PathBuf,
    /// Root-owned JSON workload registrations and access policy for Podman.
    #[arg(long, env = "SNAPSHOTD_PODMAN_POLICY")]
    podman_policy: Option<PathBuf>,
    /// The container runtime's CRI socket.
    #[arg(
        long,
        env = "SNAPSHOTD_RUNTIME_SOCKET",
        default_value = "/run/containerd/containerd.sock"
    )]
    runtime_socket: PathBuf,
    /// The kubelet's PodResources socket.
    #[arg(
        long,
        env = "SNAPSHOTD_POD_RESOURCES_SOCKET",
        default_value = "/var/lib/kubelet/pod-resources/kubelet.sock"
    )]
    pod_resources_socket: PathBuf,
    /// Directory on the node's data disk where checkpoints are kept.
    #[arg(long, env = "SNAPSHOTD_STORE_DIR")]
    store_dir: PathBuf,
    /// Pod label that opts a pod in; its value names the workload.
    #[arg(
        long,
        env = "SNAPSHOTD_LABEL",
        default_value = "snapshot.llm-d.ai/workload"
    )]
    label: String,
    /// Name of the container that runs the server.
    #[arg(long, env = "SNAPSHOTD_CONTAINER", default_value = "main")]
    container: String,
    /// vLLM's gRPC control port.
    #[arg(long, env = "SNAPSHOTD_CONTROL_PORT", default_value_t = 50051)]
    control_port: u16,
    /// vLLM's HTTP port, which serves the `/checkpoint` routes in the Python
    /// and the Rust frontend.
    #[arg(long, env = "SNAPSHOTD_HTTP_PORT", default_value_t = 8000)]
    http_port: u16,
    /// How a pod's checkpoint lifecycle is driven when the pod does not name
    /// a transport: over the gRPC control port or the HTTP port.
    #[arg(
        long,
        env = "SNAPSHOTD_CONTROL_TRANSPORT",
        value_enum,
        default_value_t = Transport::Grpc
    )]
    control_transport: Transport,
    /// Pod annotation that names a pod's transport, `grpc` or `http`.
    #[arg(
        long,
        env = "SNAPSHOTD_CONTROL_ANNOTATION",
        default_value = "snapshot.llm-d.ai/control"
    )]
    control_annotation: String,
    /// Free space the store must have before a checkpoint is taken.
    #[arg(long, env = "SNAPSHOTD_MIN_FREE_GIB", default_value_t = 256)]
    min_free_gib: u64,
    /// Total GiB the default store class may hold across all namespaces (`0`
    /// for unlimited, bounded only by `--min-free-gib`).
    #[arg(long, env = "SNAPSHOTD_STORE_LIMIT_GIB", default_value_t = 0)]
    store_limit_gib: u64,
    /// GiB one namespace may hold in the store before LRU eviction runs or new
    /// checkpoints are refused (`0` for unlimited).
    #[arg(long, env = "SNAPSHOTD_NAMESPACE_LIMIT_GIB", default_value_t = 512)]
    namespace_limit_gib: u64,
    /// Hours the store keeps a revision after a pod of it last started (`0`
    /// for unlimited).
    #[arg(long, env = "SNAPSHOTD_RETAIN_HOURS", default_value_t = 168)]
    retain_hours: u64,
    /// JSON file of more store classes: an object of name to `dir` and,
    /// optionally, `min_free_gib`, `store_limit_gib`, `namespace_limit_gib`
    /// and `retain_hours`. The options above describe the class `default`.
    #[arg(long, env = "SNAPSHOTD_CLASSES_FILE")]
    classes_file: Option<PathBuf>,
    /// Pod annotation that names the store class a pod's checkpoints go to.
    #[arg(
        long,
        env = "SNAPSHOTD_CLASS_ANNOTATION",
        default_value = "snapshot.llm-d.ai/class"
    )]
    class_annotation: String,
    /// Seconds between looks at the stores, which measure them and remove
    /// what is past its retention.
    #[arg(long, env = "SNAPSHOTD_SWEEP_S", default_value_t = 600)]
    sweep_s: u64,
    /// Address to serve Prometheus metrics on, at /metrics.
    #[arg(long, env = "SNAPSHOTD_METRICS_LISTEN", default_value = "0.0.0.0:9090")]
    metrics_listen: SocketAddr,
    /// Pod labels that name a pod's revision, in order; the first a pod
    /// carries is used.
    #[arg(
        long,
        env = "SNAPSHOTD_REVISION_LABEL",
        value_delimiter = ',',
        default_value = "disaggregatedset.x-k8s.io/revision,leaderworkerset.sigs.k8s.io/template-revision-hash,pod-template-hash"
    )]
    revision_label: Vec<String>,
    /// Pod label that names a workload's role, such as prefill or decode. Pods
    /// of one workload in different roles keep separate checkpoints. Empty to
    /// ignore roles.
    #[arg(
        long,
        env = "SNAPSHOTD_ROLE_LABEL",
        default_value = "disaggregatedset.x-k8s.io/role"
    )]
    role_label: String,
    /// Pod label that names which pod of a multi-pod group a pod is. Empty
    /// to treat every pod as a whole replica.
    #[arg(
        long,
        env = "SNAPSHOTD_MEMBER_LABEL",
        default_value = "leaderworkerset.sigs.k8s.io/worker-index"
    )]
    member_label: String,
    /// Pod annotation that says how many pods a group has. The member label
    /// counts only when it is above 1.
    #[arg(
        long,
        env = "SNAPSHOTD_GROUP_SIZE_ANNOTATION",
        default_value = "leaderworkerset.sigs.k8s.io/size"
    )]
    group_size_annotation: String,
    /// Seconds between looks at the runtime's pods.
    #[arg(long, env = "SNAPSHOTD_POLL_S", default_value_t = 2, value_parser = clap::value_parser!(u64).range(1..=30))]
    poll_s: u64,
    /// Seconds a pod's server container may take to start.
    #[arg(long, env = "SNAPSHOTD_CONTAINER_TIMEOUT_S", default_value_t = 600)]
    container_timeout_s: u64,
    /// Seconds a pod's shim may take to listen.
    #[arg(long, env = "SNAPSHOTD_SHIM_TIMEOUT_S", default_value_t = 60)]
    shim_timeout_s: u64,
    /// Seconds a server may take to cold boot.
    #[arg(long, env = "SNAPSHOTD_BOOT_TIMEOUT_S", default_value_t = 3600)]
    boot_timeout_s: u64,
    /// Maximum seconds for a pod's complete startup/checkpoint/restore operation.
    #[arg(long, env = "SNAPSHOTD_OPERATION_TIMEOUT_S", default_value_t = 5400,
        value_parser = clap::value_parser!(u64).range(1..=86390))]
    operation_timeout_s: u64,
    /// Upper bound reserved for each checkpoint capture or peer pull, in GiB.
    #[arg(long, env = "SNAPSHOTD_MAX_CHECKPOINT_GIB", default_value_t = 64, value_parser = clap::value_parser!(u64).range(1..=1048576))]
    max_checkpoint_gib: u64,
    /// Simultaneous checkpoint/restore operations on this node.
    #[arg(long, env = "SNAPSHOTD_MAX_OPERATIONS", default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..=1024))]
    max_operations: u32,
    /// Seconds before a pod that could not be handled is tried again.
    #[arg(long, env = "SNAPSHOTD_RETRY_S", default_value_t = 10)]
    retry_s: u64,
    /// Pods that must fail to restore a checkpoint in a row, each in a step
    /// that reads the image, before it is removed from this node.
    #[arg(long, env = "SNAPSHOTD_CONDEMN_AFTER", default_value = "2")]
    condemn_after: CondemnAfter,
    /// Encrypt checkpoint files at rest in the node's local store with
    /// AES-256-GCM (FIPS 140-3 internal IV generation). Set `--store-encrypt=false`
    /// to store checkpoints in plaintext.
    #[arg(
        long,
        env = "SNAPSHOTD_STORE_ENCRYPT",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    store_encrypt: bool,
    /// File holding a 32-byte raw or 64-hex-character AES-256 key for
    /// node-local checkpoint encryption. When omitted and `--store-encrypt=true`,
    /// an ephemeral per-boot key is generated in memory.
    #[arg(long, env = "SNAPSHOTD_STORE_KEY_FILE")]
    store_key_file: Option<PathBuf>,
    #[command(flatten)]
    pod: pod::Options,
    #[command(flatten)]
    timeslice: timeslice::Args,
    #[cfg(feature = "nixl")]
    #[command(flatten)]
    peers: peer::Args,
}

struct Node {
    budgets: Arc<Budgets>,
    operations: tokio::sync::Semaphore,
    platform: Arc<dyn Platform>,
    args: Args,
    environment: Environment,
    classes: Classes,
    store_key: Option<Arc<StoreKey>>,
    metrics: Arc<Metrics>,
    #[cfg(feature = "nixl")]
    peers: Option<Arc<Peers>>,
    /// Per-revision lock held while pulling from peers or capturing locally,
    /// so pods of the same revision starting together do not duplicate work.
    revisions: std::sync::Mutex<HashMap<RevisionKey, Arc<tokio::sync::Mutex<()>>>>,
}

impl Node {
    fn store_key_id(&self) -> Option<&str> {
        self.store_key.as_deref().map(StoreKey::key_id)
    }

    fn revision_turn(&self, revision: &RevisionKey) -> Result<Arc<tokio::sync::Mutex<()>>> {
        let mut revisions = self
            .revisions
            .lock()
            .map_err(|_| anyhow::anyhow!("revision lock poisoned"))?;
        Ok(Arc::clone(revisions.entry(revision.clone()).or_default()))
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Image {
    Absent,
    Usable(ImageId),
    /// This pod cannot take it.
    Unusable(String),
    /// No pod on this node can take it.
    Stale(String),
}

impl Image {
    #[cfg(test)]
    fn of(store: &RevisionStore, gpus: &[Gpu], node: &Environment) -> Result<Self> {
        Self::of_with_key(store, gpus, node, None)
    }

    fn of_with_key(
        store: &RevisionStore,
        gpus: &[Gpu],
        node: &Environment,
        expected_key_id: Option<&str>,
    ) -> Result<Self> {
        if !store.image_ready() {
            return Ok(Self::Absent);
        }
        let image = store.image_dir();
        let manifest = Manifest::load(&image)?;
        if let Some(reason) = manifest.key_refusal(expected_key_id) {
            return Ok(Self::Stale(reason));
        }
        Ok(match manifest.refusal(&image, gpus, node)? {
            Some(Refusal::Pod(reason)) => Self::Unusable(reason),
            Some(Refusal::Node(reason)) => Self::Stale(reason),
            None => match manifest.image {
                Some(id) => Self::Usable(id),
                None => Self::Stale(NO_IMAGE_ID.to_string()),
            },
        })
    }
}

/// What this node has already done to replace the revision's checkpoint in
/// its current environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recaptured {
    Never,
    /// Once, after its checkpoint went stale or was condemned.
    Once,
    /// A recapture was condemned too; no more captures are taken.
    Abandoned,
}

impl Recaptured {
    fn of(store: &RevisionStore, node: &Environment) -> Result<Self> {
        if store.abandoned_for()?.as_ref() == Some(node) {
            return Ok(Self::Abandoned);
        }
        Ok(if store.recaptured_for()?.as_ref() == Some(node) {
            Self::Once
        } else {
            Self::Never
        })
    }

    /// Mark a condemn: the first in an environment leads to a recapture,
    /// the next one ends captures in it.
    fn after_condemn(store: &RevisionStore, node: &Environment) -> Result<Self> {
        if store.recaptured_for()?.as_ref() == Some(node) {
            store.record_abandon(node)?;
            Ok(Self::Abandoned)
        } else {
            store.record_recapture(node)?;
            Ok(Self::Once)
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Plan {
    Restore(ImageId),
    Capture,
    /// Replace a stale checkpoint with one taken from this pod.
    Recapture(String),
    ColdBoot(String),
}

impl Plan {
    /// `room` is whether the store can take a new checkpoint.
    fn choose(failed_before: bool, image: Image, room: Result<()>, recaptured: Recaptured) -> Self {
        if failed_before {
            return Self::ColdBoot("a checkpoint or restore failed in this pod before".to_string());
        }
        match (image, room) {
            (Image::Usable(id), _) => Self::Restore(id),
            (Image::Unusable(reason), _) => Self::ColdBoot(format!(
                "the node's checkpoint cannot be restored into it: {reason}"
            )),
            (Image::Stale(reason), _) if recaptured != Recaptured::Never => {
                Self::ColdBoot(format!(
                    "the node's checkpoint is stale ({reason}), and it was already recaptured \
                     in this environment"
                ))
            }
            (Image::Stale(reason), Ok(())) => Self::Recapture(reason),
            (Image::Stale(reason), Err(error)) => Self::ColdBoot(format!(
                "the node's checkpoint is stale ({reason}), and no new one can be taken: {error:#}"
            )),
            (Image::Absent, _) if recaptured == Recaptured::Abandoned => Self::ColdBoot(
                "the revision's checkpoint was condemned again after it was recaptured in this \
                 environment, so no more are taken"
                    .to_string(),
            ),
            (Image::Absent, Ok(())) => Self::Capture,
            (Image::Absent, Err(error)) => Self::ColdBoot(format!("{error:#}")),
        }
    }
}

#[derive(Clone, Copy)]
enum Served {
    StartedEarlier,
    Restored,
    ColdBooted,
    Captured,
}

impl Served {
    fn how(self) -> How {
        match self {
            Self::StartedEarlier => How::StartedEarlier,
            Self::Restored => How::Restore,
            Self::ColdBooted => How::ColdBoot,
            Self::Captured => How::Capture,
        }
    }
}

impl fmt::Display for Served {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::StartedEarlier => "started before this daemon",
            Self::Restored => "restore",
            Self::ColdBooted => "cold boot",
            Self::Captured => "cold boot, checkpoint, restore",
        })
    }
}

async fn container_init(
    runtime: &mut dyn ContainerRuntime,
    sandbox: &Sandbox,
    name: &str,
    within: Duration,
) -> Result<HostPid> {
    let deadline = Instant::now() + within;
    loop {
        if let Some(pid) = runtime.pid(sandbox, name).await? {
            return Ok(HostPid(pid));
        }
        ensure!(Instant::now() < deadline, "container {name} did not start");
        sleep(Duration::from_secs(1)).await;
    }
}

impl Args {
    /// Resolve the vLLM control endpoint for a pod. Unrecognized annotation
    /// values fall back to the node default with a warning.
    fn control(&self, sandbox: &Sandbox, address: IpAddr) -> Endpoint {
        let named = sandbox.annotations.get(&self.control_annotation);
        let transport = Transport::named(named.map(String::as_str), self.control_transport)
            .unwrap_or_else(|error| {
                warn!(
                    annotation = %self.control_annotation,
                    error = %format_args!("{error:#}"),
                    fallback = ?self.control_transport,
                    "using the node's control transport"
                );
                self.control_transport
            });
        let port = match transport {
            Transport::Grpc => self.control_port,
            Transport::Http => self.http_port,
        };
        Endpoint {
            transport,
            address: SocketAddr::new(address, port),
        }
    }

    fn labels(&self) -> Labels<'_> {
        Labels {
            workload: &self.label,
            role: &self.role_label,
            member: &self.member_label,
            group_size: &self.group_size_annotation,
            revision: &self.revision_label,
        }
    }
}

/// Which labels name a pod's workload, role, group member and revision.
struct Labels<'a> {
    workload: &'a str,
    role: &'a str,
    member: &'a str,
    group_size: &'a str,
    revision: &'a [String],
}

impl Labels<'_> {
    fn workload(&self, sandbox: &Sandbox) -> Result<Workload> {
        let name = sandbox
            .labels
            .get(self.workload)
            .context("the opt-in label is gone")?;
        let role = configured(self.role)
            .and_then(|label| sandbox.labels.get(label))
            .map(String::as_str);
        Workload::new(name, role, self.member(sandbox)?)
    }

    fn member(&self, sandbox: &Sandbox) -> Result<Option<u32>> {
        let (Some(label), Some(annotation)) =
            (configured(self.member), configured(self.group_size))
        else {
            return Ok(None);
        };
        let Some(size) = sandbox.annotations.get(annotation) else {
            return Ok(None);
        };
        let size: u32 = size
            .parse()
            .with_context(|| format!("{annotation} is {size:?}, not a pod count"))?;
        if size <= 1 {
            return Ok(None);
        }
        let member = sandbox
            .labels
            .get(label)
            .with_context(|| format!("a pod of a group of {size} has no {label} label"))?;
        member
            .parse()
            .map(Some)
            .with_context(|| format!("{label} is {member:?}, not a pod index"))
    }

    fn revision_of(&self, sandbox: &Sandbox) -> Result<RevisionKey> {
        let hash = self
            .revision
            .iter()
            .find_map(|label| sandbox.labels.get(label))
            .with_context(|| {
                format!(
                    "the pod has none of the revision labels {}",
                    self.revision.join(", ")
                )
            })?;
        RevisionKey::new(&sandbox.namespace, self.workload(sandbox)?, hash)
    }

    /// The workload as metrics name it, which is how the store names it.
    fn workload_of(&self, sandbox: &Sandbox) -> String {
        match self.workload(sandbox) {
            Ok(workload) => workload.to_string(),
            Err(_) => sandbox
                .labels
                .get(self.workload)
                .cloned()
                .unwrap_or_default(),
        }
    }
}

fn configured(label: &str) -> Option<&str> {
    (!label.is_empty()).then_some(label)
}

fn record_evictions(metrics: &Metrics, class_name: &str, evicted: &[Eviction]) {
    for eviction in evicted {
        info!(
            class = class_name,
            revision = %eviction.revision,
            reason = ?eviction.reason,
            gib = %report::gib(eviction.bytes),
            "evicted a least-recently-used revision to enforce store limits"
        );
        metrics.evicted(class_name, eviction.reason, 1, eviction.bytes);
    }
}

async fn ensure_room_with_eviction(
    metrics: &Metrics,
    class_name: &str,
    class: &Class,
    revision: &RevisionKey,
) -> Result<()> {
    let class = class.clone();
    let rev = revision.clone();
    match process::blocking(move || class.make_room(&rev)).await {
        Ok((room, evicted)) => {
            record_evictions(metrics, class_name, &evicted);
            if room.is_err() {
                metrics.quota_refused(class_name, revision.namespace());
            }
            room
        }
        Err(error) => {
            metrics.quota_refused(class_name, revision.namespace());
            Err(error)
        }
    }
}

/// Resolve identity and authorization before reading or creating a checkpoint.
async fn authorize(node: &Node, sandbox: &Sandbox) -> Result<(RevisionKey, Attestation)> {
    let identity = node.platform.identity(sandbox).await?;
    let mut keyed = sandbox.clone();
    if let Some(owner) = &identity.owner {
        keyed
            .labels
            .insert(node.args.label.clone(), owner.name.clone());
    }
    let revision = node.args.labels().revision_of(&keyed)?;
    let subject = &identity.subject;
    match node
        .platform
        .authorizer()?
        .may_read(subject, &revision)
        .await?
    {
        Verdict::Allowed => Ok((revision.clone(), identity.attestation(&revision))),
        Verdict::Denied(reason) => Err(access::AccessError::Denied {
            user: subject.user.clone(),
            revision: revision.to_string(),
            reason,
        }
        .into()),
    }
}

/// Missing, malformed and foreign attestations never reach CRIU or retirement.
fn identity_refusal(store: &RevisionStore, expected: &Attestation) -> Option<String> {
    if !store.image_ready() {
        return None;
    }
    match Manifest::load(&store.image_dir()) {
        Ok(manifest) => manifest.identity_refusal(expected),
        Err(error) => Some(format!("cannot verify checkpoint identity: {error:#}")),
    }
}

#[cfg(feature = "nixl")]
async fn pull_from_peers(
    peers: &Arc<Peers>,
    class_name: &str,
    class: &Class,
    store: &RevisionStore,
    metrics: &Metrics,
    expected: &Attestation,
    reservation: &Arc<Reservation>,
) -> Result<()> {
    let revision = store.revision();
    if let Err(error) = ensure_room_with_eviction(metrics, class_name, class, revision).await {
        warn!(
            class = class_name,
            %revision,
            error = %format_args!("{error:#}"),
            "skipping peer pull: no room in store"
        );
        return Ok(());
    }
    info!("this node has no checkpoint of the revision; asking the other nodes");
    let asked = Instant::now();
    let condemned = store.condemned()?;
    match peers
        .pull(class_name, class, store, &condemned, expected, reservation)
        .await?
    {
        Some(peer) => info!(
            %peer,
            seconds = %seconds(asked),
            gib = %report::gib(directory_bytes(&store.image_dir())),
            "pulled the checkpoint from a peer"
        ),
        None => info!(seconds = %seconds(asked), "no other node has it"),
    }
    Ok(())
}

async fn cold_boot(
    node: &Node,
    pod: &Pod,
    shim: &mut ShimClient,
) -> Result<(PodPid, Control, Lifecycle)> {
    let asked = Instant::now();
    let server = shim.start().await?;
    let within = Duration::from_secs(node.args.boot_timeout_s);
    let (control, state) = Control::connect_when_up(pod.control(), within).await?;
    info!(seconds = %seconds(asked), ?state, "the server is up");
    node.metrics.stepped(Step::ColdBoot, asked.elapsed());
    Ok((server, control, state))
}

async fn cold_boot_only(
    node: &Node,
    pod: &Pod,
    shim: &mut ShimClient,
    because: String,
) -> Result<Served> {
    let _in_flight = node.metrics.in_flight(InFlightState::ColdBoot);
    warn!(because, "cold booting, with no checkpoint taken");
    let (_, control, state) = cold_boot(node, pod, shim).await?;
    if state == Lifecycle::Prepared {
        pod.resume(control, &node.metrics).await?;
    }
    Ok(Served::ColdBooted)
}

/// Record a failed restore of the node's checkpoint against it, and
/// condemn it once enough pods failed it in a row.
fn hold_against(
    node: &Node,
    pod: &Pod,
    store: &RevisionStore,
    image: ImageId,
    error: &anyhow::Error,
) -> Result<()> {
    store.record_restore_failure(image, StepFailed::of(error), error)?;
    let pods = store.failing_pods(&image)?;
    if !node.args.condemn_after.reached_by(pods)
        || !store.condemn(&image, &pod.restore_log_tail())?
    {
        return Ok(());
    }
    warn!(
        %image,
        pods,
        "condemned the node's checkpoint: pods failed to restore it in a row; removed it"
    );
    let (namespace, workload) = (
        store.revision().namespace(),
        store.revision().workload().to_string(),
    );
    node.metrics.condemned(namespace, &workload);
    if Recaptured::after_condemn(store, &node.environment)? == Recaptured::Abandoned {
        node.metrics.abandoned(namespace, &workload);
        warn!(
            environment = %node.environment,
            "the revision was already recaptured in this environment; its pods cold boot on \
             this node from now on"
        );
    }
    Ok(())
}

/// `image` is the node's checkpoint the pod was restored from, if it was.
async fn adopt_or_give_up(
    node: &Node,
    restored: Result<PodPid>,
    pod: &Pod,
    store: &RevisionStore,
    image: Option<ImageId>,
    shim: &mut ShimClient,
) -> Result<()> {
    let error = match restored {
        Ok(server) => {
            if let Some(image) = image
                && let Err(error) = store.record_restored(image)
            {
                warn!(error = %format_args!("{error:#}"), "the restore is not recorded");
            }
            return shim.adopt(server).await;
        }
        Err(error) => error,
    };
    pod.log_server_tail();
    if let Some(image) = image
        && let Err(error) = hold_against(node, pod, store, image, &error)
    {
        warn!(
            error = %format_args!("{error:#}"),
            "the failure is not held against the checkpoint"
        );
    }
    if let Err(error) = store.record_failure(&error) {
        warn!(error = %format_args!("{error:#}"), "the failure is not recorded");
    }
    if let Err(error) = shim.fail().await {
        warn!(error = %format_args!("{error:#}"), "the shim was not told to start over");
    }
    Err(error.context("the container starts over cold"))
}

#[allow(clippy::too_many_arguments)]
async fn plan_for(
    store: &RevisionStore,
    pod: &Pod,
    class_name: &str,
    class: &Class,
    revision: &RevisionKey,
    environment: &Environment,
    expected_key_id: Option<&str>,
    metrics: &Metrics,
) -> Result<Plan> {
    let recaptured = match Recaptured::of(store, environment) {
        Ok(recaptured) => recaptured,
        Err(error) => {
            warn!(
                error = %format_args!("{error:#}"),
                "taking the revision as already recaptured"
            );
            Recaptured::Once
        }
    };
    let image = Image::of_with_key(store, pod.gpus(), environment, expected_key_id)?;
    let room = match image {
        Image::Absent | Image::Stale(_) if !store.failed_before() => {
            ensure_room_with_eviction(metrics, class_name, class, revision).await
        }
        _ => Ok(()),
    };
    Ok(Plan::choose(store.failed_before(), image, room, recaptured))
}

async fn restore_from_store(
    node: &Node,
    pod: &Pod,
    store: &RevisionStore,
    image: ImageId,
    shim: &mut ShimClient,
) -> Result<Served> {
    let _in_flight = node.metrics.in_flight(InFlightState::Restore);
    info!(%image, "restoring the revision's checkpoint");
    let asked = Instant::now();
    let restored = pod
        .restore(&store.image_dir(), node.store_key.as_ref(), &node.metrics)
        .await;
    adopt_or_give_up(node, restored, pod, store, Some(image), shim).await?;
    node.metrics.stepped(Step::Restore, asked.elapsed());
    Ok(Served::Restored)
}

async fn bring_up(
    node: &Node,
    sandbox: &Sandbox,
    pod: &Pod,
    shim: &mut ShimClient,
) -> Result<Served> {
    let args = &node.args;
    info!(
        pod = %format_args!("{}/{}", sandbox.namespace, sandbox.name),
        address = %pod.address(),
        transport = ?pod.control().transport,
        gpus = pod.gpus().len(),
        visible_gpus = pod.visible_gpus(),
        pid = %pod.init(),
        "new pod"
    );
    pod.mount_tools().await?;
    let authorized = tokio::time::timeout(Duration::from_secs(10), authorize(node, sandbox))
        .await
        .context("workload identity/authorization timed out")
        .and_then(|result| result);
    let (revision, mut attestation) = match authorized {
        Ok(authorized) => authorized,
        Err(error) => {
            let reason = format!("{error:#}");
            warn!(security = "checkpoint-access-denied", %reason, "checkpoint access denied; cold booting");
            return cold_boot_only(node, pod, shim, reason).await;
        }
    };
    let fingerprint = tokio::time::timeout(
        Duration::from_secs(30),
        node.platform
            .fingerprint(sandbox, &args.container, pod.init().0),
    )
    .await
    .context("workload fingerprint resolution timed out")
    .and_then(|result| result);
    match fingerprint {
        Ok(value) => attestation.fingerprint = Some(value),
        Err(error) => {
            return cold_boot_only(
                node,
                pod,
                shim,
                format!("immutable workload fingerprint unavailable: {error:#}"),
            )
            .await;
        }
    }
    info!(%revision, "keyed the pod's revision");
    let named = sandbox.annotations.get(&args.class_annotation);
    let class_name = named.map(String::as_str).unwrap_or(DEFAULT_CLASS);
    let class = match node.classes.get(named.map(String::as_str)) {
        Ok(class) => class,
        Err(error) => return cold_boot_only(node, pod, shim, format!("{error:#}")).await,
    };
    if let Some(member) = revision.workload().member() {
        let because = format!(
            "pod {member} of a multi-pod group; its group would have to be captured and restored together"
        );
        return cold_boot_only(node, pod, shim, because).await;
    }
    let _slot = node
        .operations
        .acquire()
        .await
        .context("operation slots closed")?;
    let store = match RevisionStore::open(&class.dir, &revision, &sandbox.uid) {
        Ok(store) => store,
        Err(error) => return cold_boot_only(node, pod, shim, format!("{error:#}")).await,
    };
    if let Some(reason) = identity_refusal(&store, &attestation) {
        warn!(security = "foreign-checkpoint", %revision, %reason, "checkpoint identity refused");
        return cold_boot_only(node, pod, shim, reason).await;
    }
    if !store.failed_before()
        && let Image::Usable(image) =
            Image::of_with_key(&store, pod.gpus(), &node.environment, node.store_key_id())?
    {
        return restore_from_store(node, pod, &store, image, shim).await;
    }
    let turn = node.revision_turn(&revision)?;
    let guard = turn.lock().await;
    #[cfg(feature = "nixl")]
    if let Some(peers) = &node.peers
        && !store.image_ready()
        && !store.failed_before()
    {
        let _in_flight = node.metrics.in_flight(InFlightState::Pull);
        let asked = Instant::now();
        let reservation =
            match node
                .budgets
                .reserve(class, &revision, args.max_checkpoint_gib << 30)
            {
                Ok(reservation) => reservation,
                Err(error) => return cold_boot_only(node, pod, shim, format!("{error:#}")).await,
            };
        let _staging = StagingGuard::new(&store);
        within_budget(
            &reservation,
            store.staging_dir(),
            pull_from_peers(
                peers,
                class_name,
                class,
                &store,
                &node.metrics,
                &attestation,
                &reservation,
            ),
        )
        .await?;
        if store.image_ready() {
            node.metrics.stepped(Step::Pull, asked.elapsed());
        }
    }
    // Another pod may have published while this one waited for the revision.
    if let Some(reason) = identity_refusal(&store, &attestation) {
        return cold_boot_only(node, pod, shim, reason).await;
    }
    match plan_for(
        &store,
        pod,
        class_name,
        class,
        &revision,
        &node.environment,
        node.store_key_id(),
        &node.metrics,
    )
    .await?
    {
        Plan::Restore(image) => {
            drop(guard);
            restore_from_store(node, pod, &store, image, shim).await
        }
        Plan::ColdBoot(because) => {
            drop(guard);
            cold_boot_only(node, pod, shim, because).await
        }
        Plan::Capture => capture(node, pod, shim, class_name, class, &store, &attestation).await,
        Plan::Recapture(because) => {
            warn!(
                because,
                environment = %node.environment,
                "the node's checkpoint was taken in another environment; replacing it"
            );
            store.retire_image()?;
            store.record_recapture(&node.environment)?;
            capture(node, pod, shim, class_name, class, &store, &attestation).await
        }
    }
}

/// Removes the pod's `incoming-<pod>` staging directory on drop unless
/// disarmed after a successful publish, preventing multi-GB leaks if a capture
/// fails or its watch task is aborted.
struct StagingGuard<'a> {
    store: &'a RevisionStore,
    armed: bool,
}

impl<'a> StagingGuard<'a> {
    fn new(store: &'a RevisionStore) -> Self {
        Self { store, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingGuard<'_> {
    fn drop(&mut self) {
        if self.armed
            && let Err(error) = self.store.clear_staging()
        {
            warn!(
                error = %format_args!("{error:#}"),
                "could not remove staging directory"
            );
        }
    }
}

async fn capture(
    node: &Node,
    pod: &Pod,
    shim: &mut ShimClient,
    class_name: &str,
    class: &Class,
    store: &RevisionStore,
    attestation: &Attestation,
) -> Result<Served> {
    let reservation =
        match node
            .budgets
            .reserve(class, store.revision(), node.args.max_checkpoint_gib << 30)
        {
            Ok(reservation) => reservation,
            Err(error) => return cold_boot_only(node, pod, shim, format!("{error:#}")).await,
        };
    let _in_flight = node.metrics.in_flight(InFlightState::Capture);
    info!("cold booting; this pod gives the revision its checkpoint");
    let (server, control, _) = cold_boot(node, pod, shim).await?;
    store.clear_staging()?;
    let mut guard = StagingGuard::new(store);
    let staging = store.staging_dir();
    let cycled = within_budget(&reservation, staging, async {
        let asked = Instant::now();
        pod.checkpoint(
            control,
            shim,
            server,
            staging,
            class,
            store.revision(),
            CaptureIdentity {
                environment: &node.environment,
                attestation,
            },
            &node.metrics,
        )
        .await?;
        node.metrics.stepped(Step::Checkpoint, asked.elapsed());
        let asked = Instant::now();
        let restored = pod.restore(staging, None, &node.metrics).await?;
        node.metrics.stepped(Step::Restore, asked.elapsed());
        Ok(restored)
    })
    .await;
    adopt_or_give_up(node, cycled, pod, store, None, shim).await?;
    if let Some(key) = &node.store_key {
        let dir = staging.to_path_buf();
        let key = Arc::clone(key);
        process::blocking(move || -> Result<()> {
            encrypt::seal_dir(&dir, &key)?;
            let mut manifest = Manifest::load(&dir)?;
            manifest.encryption_key_id = Some(key.key_id().to_string());
            manifest.save(&dir)
        })
        .await
        .context("encrypt checkpoint at rest")?;
    }
    let class_owned = class.clone();
    let rev_owned = store.revision().clone();
    match process::blocking(move || class_owned.check_publish(&rev_owned)).await {
        Ok((Ok(()), evicted)) => {
            record_evictions(&node.metrics, class_name, &evicted);
            store.publish()?;
            guard.disarm();
            info!(image = %store.image_dir().display(), "checkpoint published on this node");
            Ok(Served::Captured)
        }
        Ok((Err(error), evicted)) => {
            record_evictions(&node.metrics, class_name, &evicted);
            node.metrics
                .quota_refused(class_name, store.revision().namespace());
            warn!(
                class = class_name,
                revision = %store.revision(),
                error = %format_args!("{error:#}"),
                "refused to publish checkpoint: exceeds store quota; dropping staged image"
            );
            Ok(Served::ColdBooted)
        }
        Err(error) => {
            node.metrics
                .quota_refused(class_name, store.revision().namespace());
            warn!(
                class = class_name,
                revision = %store.revision(),
                error = %format_args!("{error:#}"),
                "could not verify store quota before publishing; dropping staged image"
            );
            Ok(Served::ColdBooted)
        }
    }
}

async fn look_after(node: &Node, sandbox: &Sandbox) -> Result<()> {
    let args = &node.args;
    let seen = Instant::now();
    let mut runtime = node.platform.runtime().await?;
    let init = container_init(
        runtime.as_mut(),
        sandbox,
        &args.container,
        Duration::from_secs(args.container_timeout_s),
    )
    .await?;
    let mut shim = ShimClient::connect(init, Duration::from_secs(args.shim_timeout_s)).await?;
    let progress = shim.progress().await?;
    if progress.serving {
        debug!("already serving, nothing to do");
        return Ok(());
    }
    if matches!(
        progress.phase,
        snapshotd_shim::Phase::Operating
            | snapshotd_shim::Phase::Released
            | snapshotd_shim::Phase::Unknown
    ) {
        let _ = shim.fail().await;
        anyhow::bail!("interrupted or legacy shim operation; restarting the container");
    }
    shim.begin(args.operation_timeout_s + 10).await?;
    let operation = async {
        let allotted = node.platform.gpus(sandbox, &args.container).await?;
        let control = args.control(sandbox, runtime.address(sandbox).await?);
        let pod = Pod::new(init, control, &args.pod, &allotted)?;
        let served = if progress.started {
            info!("the server was started before this daemon; waiting for it to run");
            let boot = Duration::from_secs(args.boot_timeout_s);
            let (control, state) = Control::connect_when_up(pod.control(), boot).await?;
            if state == Lifecycle::Prepared {
                pod.resume(control, &node.metrics).await?;
            }
            Served::StartedEarlier
        } else {
            bring_up(node, sandbox, &pod, &mut shim).await?
        };
        shim.serving().await?;
        info!(seconds = %seconds(seen), how = %served, "serving");
        node.metrics.served(
            &sandbox.namespace,
            &workload_of(node, sandbox),
            served.how(),
        );
        Ok(())
    };
    let result = tokio::time::timeout(Duration::from_secs(args.operation_timeout_s), operation)
        .await
        .context("pod operation timed out")
        .and_then(|result| result);
    if result.is_err() {
        let _ = shim.fail().await;
    }
    result
}

fn workload_of(node: &Node, sandbox: &Sandbox) -> String {
    node.args.labels().workload_of(sandbox)
}

/// Remove what is past its retention and measure what is left.
async fn look_at_stores(node: &Arc<Node>) {
    let node = Arc::clone(node);
    let looked = tokio::task::spawn_blocking(move || {
        let mut seen = Vec::new();
        for (name, class) in node.classes.iter() {
            match class.sweep(SystemTime::now()) {
                Ok(removed) => {
                    for (revision, bytes) in &removed {
                        info!(
                            class = name,
                            %revision,
                            gib = %report::gib(*bytes),
                            "removed a revision no pod has started within its retention"
                        );
                    }
                    let bytes = removed.iter().map(|(_, bytes)| bytes).sum();
                    node.metrics.swept(name, removed.len() as u64, bytes);
                }
                Err(error) => {
                    warn!(class = name, error = %format_args!("{error:#}"), "could not sweep a store")
                }
            }
            match class.evict_lru(None) {
                Ok(evicted) => record_evictions(&node.metrics, name, &evicted),
                Err(error) => {
                    warn!(class = name, error = %format_args!("{error:#}"), "could not enforce LRU quota on a store")
                }
            }
            node.metrics.store_limits(
                name,
                class.store_limit_bytes(),
                class.namespace_limit_bytes(),
            );
            seen.push((
                name.to_string(),
                class.usage(),
                class.free_bytes().unwrap_or(0),
            ));
        }
        node.metrics.stored(&seen);
    })
    .await;
    if looked.is_err() {
        warn!("a look at the stores panicked");
    }
}

fn watch(node: Arc<Node>, sandbox: Sandbox) -> JoinHandle<()> {
    let span = info_span!("pod", id = short_id(&sandbox.name));
    tokio::spawn(
        async move {
            loop {
                if let Err(error) = look_after(&node, &sandbox).await {
                    error!(
                        error = %format!("{error:#}").replace('\n', "; "),
                        "gave up on this pod for now"
                    );
                    node.metrics
                        .failed(&sandbox.namespace, &workload_of(&node, &sandbox));
                    sleep(Duration::from_secs(node.args.retry_s)).await;
                } else {
                    // A container can restart without its sandbox changing.
                    sleep(Duration::from_secs(node.args.poll_s)).await;
                }
            }
        }
        .instrument(span),
    )
}

async fn serve(args: Args) -> Result<()> {
    let classes = Classes::load(
        Class {
            dir: args.store_dir.clone(),
            min_free_gib: args.min_free_gib,
            store_limit_gib: (args.store_limit_gib > 0).then_some(args.store_limit_gib),
            namespace_limit_gib: (args.namespace_limit_gib > 0).then_some(args.namespace_limit_gib),
            retain_hours: (args.retain_hours > 0).then_some(args.retain_hours),
        },
        args.classes_file.as_deref(),
    )?;
    let _store_locks = classes.lock()?;
    classes.clean_interrupted()?;
    ensure!(
        args.pod.tools_dir.join("criu").is_file(),
        "no criu in {}",
        args.pod.tools_dir.display()
    );
    let environment = Environment::of_node(&args.pod.tools_dir)
        .context("read the environment checkpoints depend on")?;
    info!(%environment, "checkpoints are taken and checked in this environment");
    let store_key = if args.store_encrypt {
        let key = match &args.store_key_file {
            Some(path) => {
                let key = StoreKey::from_file(path)?;
                info!(
                    key_id = key.key_id(),
                    path = %path.display(),
                    "node-local checkpoint encryption enabled (key file)"
                );
                key
            }
            None => {
                let key = StoreKey::ephemeral()?;
                info!(
                    key_id = key.key_id(),
                    "node-local checkpoint encryption enabled (ephemeral per-boot key)"
                );
                key
            }
        };
        Some(Arc::new(key))
    } else {
        info!("node-local checkpoint encryption disabled (--store-encrypt=false)");
        None
    };
    let metrics = Arc::new(Metrics::default());
    metrics::start(args.metrics_listen, Arc::clone(&metrics)).await?;
    let platform: Arc<dyn Platform> = match args.platform {
        crate::platform::Backend::Kubernetes => {
            ensure!(
                args.podman_policy.is_none(),
                "--podman-policy requires --platform podman"
            );
            Arc::new(
                crate::platform::kubernetes::Kubernetes::connect(
                    args.runtime_socket.clone(),
                    args.pod_resources_socket.clone(),
                )
                .await,
            )
        }
        crate::platform::Backend::Podman => Arc::new(
            crate::platform::podman::Podman::connect(
                args.podman_socket.clone(),
                args.podman_policy
                    .clone()
                    .context("--platform podman requires --podman-policy")?,
                crate::platform::podman::Labels {
                    workload: args.label.clone(),
                    revision: args
                        .revision_label
                        .first()
                        .context("Podman requires a revision label")?
                        .clone(),
                    job: args.timeslice.job_label().into(),
                    container: args.container.clone(),
                },
            )
            .await?,
        ),
    };
    let node = Arc::new(Node {
        budgets: Arc::new(Budgets::default()),
        operations: tokio::sync::Semaphore::new(args.max_operations as usize),
        platform: Arc::clone(&platform),
        #[cfg(feature = "nixl")]
        peers: Peers::start(
            &args.peers,
            Arc::clone(&platform),
            classes.clone(),
            environment.clone(),
            store_key.clone(),
            Arc::clone(&metrics),
        )
        .await?,
        environment,
        classes,
        store_key,
        metrics,
        revisions: std::sync::Mutex::default(),
        args,
    });
    let args = &node.args;
    let mut runtime = node.platform.runtime().await?;
    timeslice::start(
        &args.timeslice,
        Arc::clone(&node.platform),
        Arc::clone(&node.metrics),
    )
    .await?;
    info!(
        label = %args.label,
        classes = %node.classes,
        tools = %args.pod.tools_dir.display(),
        platform = ?args.platform,
        runtime = %match args.platform { crate::platform::Backend::Kubernetes => &args.runtime_socket, crate::platform::Backend::Podman => &args.podman_socket }.display(),
        "watching this node's pods"
    );
    let mut watched: HashMap<String, JoinHandle<()>> = HashMap::new();
    let mut looked = None::<Instant>;
    let mut sweep: Option<JoinHandle<()>> = None;
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    loop {
        if looked.is_none_or(|at| at.elapsed() >= Duration::from_secs(args.sweep_s))
            && sweep.as_ref().is_none_or(|task| task.is_finished())
        {
            let stores = Arc::clone(&node);
            sweep = Some(tokio::spawn(async move { look_at_stores(&stores).await }));
            looked = Some(Instant::now());
        }
        match runtime.sandboxes(&args.label).await {
            Ok(sandboxes) => {
                node.metrics.set_ready(true);
                watched.retain(|id, task| {
                    let here = sandboxes.iter().any(|sandbox| &sandbox.id == id);
                    if !here {
                        task.abort();
                    }
                    here && !task.is_finished()
                });
                for sandbox in sandboxes {
                    watched
                        .entry(sandbox.id.clone())
                        .or_insert_with(|| watch(Arc::clone(&node), sandbox));
                }
            }
            Err(error) => {
                node.metrics.set_ready(false);
                warn!(error = %format_args!("{error:#}"), "could not list pods");
            }
        }
        tokio::select! {
            _ = sleep(Duration::from_secs(args.poll_s)) => continue,
            _ = terminate.recv() => {},
            _ = tokio::signal::ctrl_c() => {},
        }
        node.metrics.set_ready(false);
        for task in watched.into_values() {
            task.abort();
        }
        if let Some(task) = sweep {
            task.abort();
        }
        return Ok(());
    }
}

pub fn run(args: Args) -> Result<()> {
    #[cfg(feature = "nixl")]
    // SAFETY: called on the main thread before the Tokio runtime or lane threads start.
    unsafe {
        peer::configure_ucx_devices(&args.peers);
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("start the runtime")?;
    let result = runtime.block_on(serve(args));
    runtime.shutdown_timeout(Duration::from_secs(10));
    result
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs;
    use std::io::{self, Write};
    use std::net::{IpAddr, SocketAddr};
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    use anyhow::{Result, anyhow};
    use clap::Parser;
    use tracing_subscriber::fmt::MakeWriter;

    use crate::cuda::Gpu;
    use crate::cuinterpose;
    use crate::metrics::Metrics;
    use crate::node::environment::Environment;
    use crate::node::environment::tests::{environment, with_cpu_flags, with_driver, with_kernel};
    use crate::node::manifest::{ImageId, Manifest, NO_IMAGE_ID};
    use crate::node::pod::Pod;
    use crate::node::process::{HostPid, PodPid};
    use crate::node::step::{self, Step};
    use crate::node::{Args, Image, Labels, Node, Plan, Recaptured, hold_against};
    use crate::platform::Sandbox;
    use crate::store::{Class, Classes, RevisionKey, RevisionStore};
    use crate::vllm::{Endpoint, Transport};

    fn sandbox(labels: &[(&str, &str)]) -> Sandbox {
        grouped(labels, None)
    }

    fn grouped(labels: &[(&str, &str)], size: Option<&str>) -> Sandbox {
        Sandbox {
            id: "id".to_string(),
            uid: "uid".to_string(),
            namespace: "serving".to_string(),
            name: "pod".to_string(),
            labels: labels
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect::<HashMap<_, _>>(),
            annotations: size
                .map(|size| HashMap::from([(GROUP_SIZE.to_string(), size.to_string())]))
                .unwrap_or_default(),
        }
    }

    const WORKLOAD: (&str, &str) = ("snapshot.llm-d.ai/workload", "qwen");
    const DS_REVISION: &str = "disaggregatedset.x-k8s.io/revision";
    const DS_ROLE: &str = "disaggregatedset.x-k8s.io/role";
    const MEMBER: &str = "leaderworkerset.sigs.k8s.io/worker-index";
    const LWS_REVISION: &str = "leaderworkerset.sigs.k8s.io/template-revision-hash";
    const GROUP_SIZE: &str = "leaderworkerset.sigs.k8s.io/size";

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    fn parse(argv: &[&str]) -> Args {
        Cli::try_parse_from(argv).unwrap().args
    }

    #[derive(Clone, Default)]
    struct Logged(Arc<Mutex<Vec<u8>>>);

    impl Logged {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    impl Write for Logged {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl<'a> MakeWriter<'a> for Logged {
        type Writer = Logged;

        fn make_writer(&'a self) -> Logged {
            self.clone()
        }
    }

    fn defaults() -> Args {
        parse(&["node", "--store-dir", "/store", "--tools-dir", "/tools"])
    }

    #[test]
    fn the_default_labels_cover_deployments_and_disaggregated_sets() {
        let args = defaults();
        assert_eq!(
            args.revision_label,
            [DS_REVISION, LWS_REVISION, "pod-template-hash"]
        );
        assert_eq!(args.role_label, DS_ROLE);
        assert_eq!(args.member_label, MEMBER);
        assert_eq!(args.group_size_annotation, GROUP_SIZE);
        let listed = parse(&[
            "node",
            "--store-dir",
            "/store",
            "--tools-dir",
            "/tools",
            "--revision-label",
            "a,b",
            "--role-label",
            "",
        ]);
        assert_eq!(listed.revision_label, ["a", "b"]);
        assert_eq!(listed.role_label, "");
    }

    #[test]
    fn a_pod_annotation_picks_the_transport_and_its_port() {
        const CONTROL: &str = "snapshot.llm-d.ai/control";
        let address: IpAddr = "10.0.0.7".parse().unwrap();
        let pod = |named: Option<&str>| Sandbox {
            annotations: named
                .map(|named| HashMap::from([(CONTROL.to_string(), named.to_string())]))
                .unwrap_or_default(),
            ..sandbox(&[WORKLOAD])
        };
        let endpoint = |transport, port| Endpoint {
            transport,
            address: SocketAddr::new(address, port),
        };
        let args = defaults();
        assert_eq!(args.control_transport, Transport::Grpc);
        for (named, wanted) in [
            (None, endpoint(Transport::Grpc, 50051)),
            (Some("grpc"), endpoint(Transport::Grpc, 50051)),
            (Some("http"), endpoint(Transport::Http, 8000)),
        ] {
            assert_eq!(args.control(&pod(named), address), wanted);
        }
        let logged = Logged::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logged.clone())
            .with_ansi(false)
            .finish();
        let fallback = tracing::subscriber::with_default(subscriber, || {
            args.control(&pod(Some("rest")), address)
        });
        assert_eq!(
            fallback,
            endpoint(Transport::Grpc, 50051),
            "an unknown transport falls back to the node's"
        );
        let logged = logged.text();
        assert!(logged.contains("WARN"), "{logged}");
        assert!(
            logged.contains("using the node's control transport"),
            "{logged}"
        );
        assert!(
            logged.contains(r#"no vLLM control transport "rest""#),
            "{logged}"
        );
        assert!(logged.contains(CONTROL), "{logged}");
        assert!(logged.contains("fallback=Grpc"), "{logged}");

        let http = parse(&[
            "node",
            "--store-dir",
            "/store",
            "--tools-dir",
            "/tools",
            "--control-transport",
            "http",
            "--http-port",
            "9000",
            "--control-port",
            "6000",
        ]);
        for (named, wanted) in [
            (None, endpoint(Transport::Http, 9000)),
            (Some("http"), endpoint(Transport::Http, 9000)),
            (Some("grpc"), endpoint(Transport::Grpc, 6000)),
        ] {
            assert_eq!(http.control(&pod(named), address), wanted);
        }
    }

    #[test]
    fn roles_of_one_disaggregated_revision_get_separate_checkpoints() {
        let args = defaults();
        let labels = args.labels();
        let pod = |role: &str, slice: &str| {
            sandbox(&[
                WORKLOAD,
                (DS_REVISION, "6f9b7c"),
                (DS_ROLE, role),
                ("disaggregatedset.x-k8s.io/slice", slice),
                ("leaderworkerset.sigs.k8s.io/template-revision-hash", "aa11"),
            ])
        };
        let prefill = labels.revision_of(&pod("prefill", "0")).unwrap();
        let decode = labels.revision_of(&pod("decode", "0")).unwrap();
        assert_eq!(prefill.to_string(), "serving/qwen@prefill/6f9b7c");
        assert_eq!(decode.to_string(), "serving/qwen@decode/6f9b7c");
        assert_eq!(
            labels.revision_of(&pod("prefill", "3")).unwrap(),
            prefill,
            "slices are copies of one template and share its checkpoint"
        );
        assert_eq!(
            labels.workload_of(&pod("decode", "0")),
            decode.workload().to_string()
        );

        let next = sandbox(&[WORKLOAD, (DS_REVISION, "0c41e2"), (DS_ROLE, "prefill")]);
        assert_ne!(labels.revision_of(&next).unwrap(), prefill);
    }

    #[test]
    fn a_deployment_pod_keeps_its_key() {
        let args = defaults();
        let labels = args.labels();
        let pod = sandbox(&[WORKLOAD, ("pod-template-hash", "7b9f694bf8")]);
        assert_eq!(
            labels.revision_of(&pod).unwrap().to_string(),
            "serving/qwen/7b9f694bf8"
        );
        assert_eq!(labels.workload_of(&pod), "qwen");

        let both = sandbox(&[
            WORKLOAD,
            ("pod-template-hash", "7b9f694bf8"),
            (DS_REVISION, "6f9b7c"),
        ]);
        assert_eq!(
            labels.revision_of(&both).unwrap().to_string(),
            "serving/qwen/6f9b7c",
            "the first listed revision label wins"
        );
    }

    #[test]
    fn a_pod_without_a_revision_or_with_a_bad_role_is_refused() {
        let args = defaults();
        let labels = args.labels();
        let error = labels
            .revision_of(&sandbox(&[WORKLOAD, (DS_ROLE, "prefill")]))
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "the pod has none of the revision labels disaggregatedset.x-k8s.io/revision, leaderworkerset.sigs.k8s.io/template-revision-hash, pod-template-hash"
        );
        assert!(
            labels
                .revision_of(&sandbox(&[(DS_REVISION, "6f9b7c")]))
                .is_err()
        );
        assert!(
            labels
                .revision_of(&sandbox(&[
                    WORKLOAD,
                    (DS_REVISION, "6f9b7c"),
                    (DS_ROLE, "")
                ]))
                .is_err()
        );
    }

    #[test]
    fn pods_of_a_multi_pod_group_are_told_apart_by_member() {
        let args = defaults();
        let labels = args.labels();
        let pod = |member: &str, group: &str, size: Option<&str>| {
            grouped(
                &[
                    WORKLOAD,
                    (DS_REVISION, "6f9b7c"),
                    (DS_ROLE, "decode"),
                    (MEMBER, member),
                    ("leaderworkerset.sigs.k8s.io/group-index", group),
                ],
                size,
            )
        };
        let leader = labels.revision_of(&pod("0", "0", Some("2"))).unwrap();
        let worker = labels.revision_of(&pod("1", "0", Some("2"))).unwrap();
        assert_eq!(leader.to_string(), "serving/qwen@decode+0/6f9b7c");
        assert_eq!(worker.to_string(), "serving/qwen@decode+1/6f9b7c");
        assert_eq!(worker.workload().member(), Some(1));
        assert_eq!(
            labels.revision_of(&pod("1", "5", Some("2"))).unwrap(),
            worker,
            "groups are copies of one template and share their members' checkpoints"
        );
        for single in [Some("1"), None] {
            let whole = labels.revision_of(&pod("0", "0", single)).unwrap();
            assert_eq!(whole.to_string(), "serving/qwen@decode/6f9b7c");
            assert_eq!(whole.workload().member(), None);
        }
        for (member, size, wanted) in [
            (
                "x",
                "2",
                "leaderworkerset.sigs.k8s.io/worker-index is \"x\", not a pod index",
            ),
            (
                "1",
                "two",
                "leaderworkerset.sigs.k8s.io/size is \"two\", not a pod count",
            ),
        ] {
            let error = labels
                .revision_of(&pod(member, "0", Some(size)))
                .unwrap_err();
            assert_eq!(error.to_string(), wanted);
        }
        let lws = grouped(
            &[WORKLOAD, (LWS_REVISION, "5b6d"), (MEMBER, "3")],
            Some("4"),
        );
        assert_eq!(
            labels.revision_of(&lws).unwrap().to_string(),
            "serving/qwen+3/5b6d",
            "a LeaderWorkerSet outside a DisaggregatedSet is keyed by its own revision"
        );
        let unlabelled = grouped(&[WORKLOAD, (DS_REVISION, "6f9b7c")], Some("4"));
        assert_eq!(
            labels.revision_of(&unlabelled).unwrap_err().to_string(),
            "a pod of a group of 4 has no leaderworkerset.sigs.k8s.io/worker-index label"
        );
    }

    #[test]
    fn roles_are_ignored_when_no_role_label_is_set() {
        let labels = Labels {
            workload: WORKLOAD.0,
            role: "",
            member: "",
            group_size: "",
            revision: &[DS_REVISION.to_string()],
        };
        let pod = sandbox(&[WORKLOAD, (DS_REVISION, "6f9b7c"), (DS_ROLE, "prefill")]);
        assert_eq!(
            labels.revision_of(&pod).unwrap().to_string(),
            "serving/qwen/6f9b7c"
        );
        assert_eq!(labels.workload_of(&pod), "qwen");
    }

    #[test]
    fn the_number_of_pods_that_condemn_a_checkpoint_is_a_flag() {
        let args = defaults();
        assert!(!args.condemn_after.reached_by(1));
        assert!(args.condemn_after.reached_by(2));
        let three = parse(&[
            "node",
            "--store-dir",
            "/store",
            "--tools-dir",
            "/tools",
            "--condemn-after",
            "3",
        ]);
        assert!(!three.condemn_after.reached_by(2));
        assert!(three.condemn_after.reached_by(3));
        for bad in ["0", "-1", "two", ""] {
            assert!(
                Cli::try_parse_from([
                    "node",
                    "--store-dir",
                    "/store",
                    "--tools-dir",
                    "/tools",
                    "--condemn-after",
                    bad,
                ])
                .is_err(),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn a_pod_is_restored_captured_recaptured_or_only_cold_booted() {
        let id: ImageId = "4f1c7d1e-2b54-4c8e-9a51-0e7b1f0c2d3a".parse().unwrap();
        let usable = || Image::Usable(id);
        let restore = || Plan::Restore(id);
        let (never, once, abandoned) = (Recaptured::Never, Recaptured::Once, Recaptured::Abandoned);
        let unusable = || Image::Unusable("other GPUs".to_string());
        let stale = || Image::Stale("another driver".to_string());
        let full = || Err(anyhow!("12 bytes free"));
        let cold = |because: &str| Plan::ColdBoot(because.to_string());
        let recapture = Plan::Recapture("another driver".to_string());
        let failed = "a checkpoint or restore failed in this pod before";
        let other = "the node's checkpoint cannot be restored into it: other GPUs";
        let again = "the node's checkpoint is stale (another driver), and it was already \
                     recaptured in this environment";
        let no_room = "the node's checkpoint is stale (another driver), and no new one can be \
                       taken: 12 bytes free";
        let given_up = "the revision's checkpoint was condemned again after it was recaptured in \
                        this environment, so no more are taken";
        let cases = [
            (false, usable(), Ok(()), never, restore()),
            (false, usable(), full(), never, restore()),
            (false, usable(), Ok(()), once, restore()),
            (false, usable(), Ok(()), abandoned, restore()),
            (false, Image::Absent, Ok(()), never, Plan::Capture),
            (false, Image::Absent, Ok(()), once, Plan::Capture),
            (false, Image::Absent, Ok(()), abandoned, cold(given_up)),
            (false, Image::Absent, full(), never, cold("12 bytes free")),
            (false, Image::Absent, full(), abandoned, cold(given_up)),
            (false, unusable(), Ok(()), never, cold(other)),
            (false, unusable(), full(), never, cold(other)),
            (false, unusable(), Ok(()), once, cold(other)),
            (false, stale(), Ok(()), never, recapture),
            (false, stale(), Ok(()), once, cold(again)),
            (false, stale(), Ok(()), abandoned, cold(again)),
            (false, stale(), full(), never, cold(no_room)),
            (false, stale(), full(), once, cold(again)),
            (true, usable(), Ok(()), never, cold(failed)),
            (true, Image::Absent, Ok(()), never, cold(failed)),
            (true, unusable(), Ok(()), never, cold(failed)),
            (true, stale(), Ok(()), never, cold(failed)),
        ];
        for (number, (failed_before, image, room, recaptured, wanted)) in
            cases.into_iter().enumerate()
        {
            assert_eq!(
                Plan::choose(failed_before, image, room, recaptured),
                wanted,
                "case {number}"
            );
        }
    }

    fn gpus(minors: &[u32]) -> Vec<Gpu> {
        minors
            .iter()
            .map(|&minor| Gpu {
                uuid: format!("GPU-{minor:08x}-8867-7cb7-7ffd-202baf8a3566")
                    .parse()
                    .unwrap(),
                minor,
            })
            .collect()
    }

    fn revision_store(test: &str, pod: &str) -> (PathBuf, RevisionStore) {
        let dir =
            std::env::temp_dir().join(format!("snapshotd-node-{test}-{}", std::process::id()));
        let revision: RevisionKey = "serving/qwen/7b9f694bf8".parse().unwrap();
        let store = RevisionStore::open(&dir, &revision, pod).unwrap();
        (dir, store)
    }

    fn take(store: &RevisionStore, minors: &[u32], environment: Option<Environment>) -> ImageId {
        let id = ImageId::draw();
        take_named(store, minors, environment, Some(id));
        id
    }

    fn take_named(
        store: &RevisionStore,
        minors: &[u32],
        environment: Option<Environment>,
        image: Option<ImageId>,
    ) {
        fs::create_dir_all(store.image_dir().join("img")).unwrap();
        Manifest {
            attestation: None,
            image,
            root: PodPid(57),
            gpus: gpus(minors),
            address: "10.0.2.165".parse().unwrap(),
            environment,
            encryption_key_id: None,
        }
        .save(&store.image_dir())
        .unwrap();
    }

    #[test]
    fn the_nodes_checkpoint_is_absent_usable_unusable_or_stale() {
        let (dir, store) = revision_store("image", "a");
        let node = environment();
        assert_eq!(
            Image::of(&store, &gpus(&[4, 5]), &node).unwrap(),
            Image::Absent
        );

        let id = take(&store, &[4, 5], Some(environment()));
        assert_eq!(
            Image::of(&store, &gpus(&[4, 5]), &node).unwrap(),
            Image::Usable(id)
        );
        assert_eq!(
            Image::of(&store, &gpus(&[6, 7]), &node).unwrap(),
            Image::Usable(id),
            "unshared memory moves to other minors"
        );
        assert_eq!(
            Image::of(
                &store,
                &gpus(&[4, 5]),
                &with_kernel("6.12.0-55.el10.x86_64")
            )
            .unwrap(),
            Image::Usable(id),
            "a kernel change is only logged"
        );
        assert_eq!(
            Image::of(
                &store,
                &gpus(&[4, 5]),
                &with_cpu_flags(Some(&["avx2", "avx512f", "fpu", "sse4_2", "vaes"]))
            )
            .unwrap(),
            Image::Usable(id),
            "a node with more CPU flags takes it"
        );
        assert_eq!(
            Image::of(
                &store,
                &gpus(&[4, 5]),
                &with_cpu_flags(Some(&["avx2", "fpu", "sse4_2"]))
            )
            .unwrap(),
            Image::Stale("it was taken on a CPU with flags the node lacks: avx512f".to_string()),
            "a node without one of its CPU flags cannot take it"
        );
        assert_eq!(
            Image::of(&store, &gpus(&[4]), &node).unwrap(),
            Image::Unusable("it ran on 2 GPUs and the pod has 1".to_string())
        );
        cuinterpose::Manifest {
            libraries: Default::default(),
            pids: vec![675, 676],
        }
        .save(&store.image_dir().join("img"))
        .unwrap();
        assert!(
            matches!(
                Image::of(&store, &gpus(&[6, 7]), &node).unwrap(),
                Image::Unusable(reason) if reason.contains("share GPU memory")
            ),
            "shared memory on other minors is still this pod's problem"
        );

        let upgraded = with_driver("580.82.07");
        assert_eq!(
            Image::of(&store, &gpus(&[4, 5]), &upgraded).unwrap(),
            Image::Stale(
                "it was taken under NVIDIA driver 580.65.06 and the node runs 580.82.07"
                    .to_string()
            )
        );
        assert!(
            matches!(
                Image::of(&store, &gpus(&[6, 7]), &upgraded).unwrap(),
                Image::Stale(_)
            ),
            "a stale image is replaced even when this pod could not take it"
        );

        take(&store, &[4, 5], None);
        assert_eq!(
            Image::of(&store, &gpus(&[4, 5]), &node).unwrap(),
            Image::Stale("it records no environment".to_string())
        );

        take_named(&store, &[4, 5], Some(environment()), None);
        assert_eq!(
            Image::of(&store, &gpus(&[4, 5]), &node).unwrap(),
            Image::Stale(NO_IMAGE_ID.to_string())
        );

        fs::write(store.image_dir().join("manifest.json"), "{").unwrap();
        assert!(Image::of(&store, &gpus(&[4, 5]), &node).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_stale_checkpoint_is_recaptured_once_per_environment() {
        let (dir, ours) = revision_store("recapture", "a");
        let (_, theirs) = revision_store("recapture", "b");
        let before = environment();
        let after = with_driver("580.82.07");
        let plan = |store: &RevisionStore, node: &Environment| {
            let recaptured = Recaptured::of(store, node).unwrap();
            Plan::choose(
                store.failed_before(),
                Image::of(store, &gpus(&[4, 5]), node).unwrap(),
                Ok(()),
                recaptured,
            )
        };

        let first = take(&ours, &[4, 5], Some(before.clone()));
        assert_eq!(plan(&theirs, &before), Plan::Restore(first));
        assert!(matches!(plan(&ours, &after), Plan::Recapture(_)));
        ours.retire_image().unwrap();
        ours.record_recapture(&after).unwrap();
        assert_eq!(
            plan(&theirs, &after),
            Plan::Capture,
            "while the recapture runs, another pod captures too"
        );
        let second = take(&ours, &[4, 5], Some(after.clone()));
        assert_eq!(plan(&theirs, &after), Plan::Restore(second));

        take(&ours, &[4, 5], Some(before.clone()));
        assert!(
            matches!(plan(&theirs, &after), Plan::ColdBoot(reason) if reason.contains("already recaptured")),
            "a recapture that comes out stale again is not repeated"
        );

        let later = with_driver("590.12");
        assert!(
            matches!(plan(&theirs, &later), Plan::Recapture(_)),
            "the next driver upgrade recaptures again"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    fn fresh_store(test: &str) -> (PathBuf, RevisionStore) {
        let (dir, _) = revision_store(test, "a");
        fs::remove_dir_all(&dir).unwrap();
        revision_store(test, "a")
    }

    fn node(dir: &std::path::Path, environment: Environment) -> Node {
        let args = defaults();
        Node {
            budgets: Arc::new(crate::store::Budgets::default()),
            operations: tokio::sync::Semaphore::new(2),
            platform: Arc::new(crate::platform::kubernetes::Kubernetes::new(
                None,
                PathBuf::new(),
                PathBuf::new(),
            )),
            classes: Classes::load(
                Class {
                    dir: dir.to_path_buf(),
                    min_free_gib: 0,
                    store_limit_gib: None,
                    namespace_limit_gib: None,
                    retain_hours: None,
                },
                None,
            )
            .unwrap(),
            environment,
            store_key: None,
            metrics: Arc::new(Metrics::default()),
            #[cfg(feature = "nixl")]
            peers: None,
            revisions: Mutex::default(),
            args,
        }
    }

    #[test]
    fn revision_turn_shares_a_lock_per_revision() {
        let dir = std::env::temp_dir().join(format!("snapshotd-turn-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let node = node(&dir, with_driver("580.12"));
        let rev_a: RevisionKey = "serving/qwen/aaa".parse().unwrap();
        let rev_b: RevisionKey = "serving/qwen/bbb".parse().unwrap();
        let lock_a1 = node.revision_turn(&rev_a).unwrap();
        let lock_a2 = node.revision_turn(&rev_a).unwrap();
        let lock_b = node.revision_turn(&rev_b).unwrap();
        assert!(Arc::ptr_eq(&lock_a1, &lock_a2));
        assert!(!Arc::ptr_eq(&lock_a1, &lock_b));
        fs::remove_dir_all(dir).unwrap();
    }

    /// A deliberately non-Kubernetes authority proves that the orchestration
    /// layer uses the platform's verified principal, not ServiceAccount syntax.
    struct LocalAuthority {
        allowed: bool,
    }

    #[tonic::async_trait]
    impl crate::access::Authorizer for LocalAuthority {
        async fn authenticate(
            &self,
            _: &str,
            _: &str,
        ) -> Result<crate::access::Subject, crate::access::AccessError> {
            Err(crate::access::AccessError::Authentication(
                "unused in this test",
            ))
        }
        async fn require(
            &self,
            _: &crate::access::Subject,
            _: crate::access::Permission,
        ) -> Result<(), crate::access::AccessError> {
            Err(crate::access::AccessError::Forbidden)
        }
        async fn may_read(
            &self,
            subject: &crate::access::Subject,
            revision: &RevisionKey,
        ) -> Result<crate::access::Verdict, crate::access::AccessError> {
            assert_eq!(subject.user, "unix:1001");
            assert_eq!(revision.to_string(), "serving/real-workload/abc");
            Ok(if self.allowed {
                crate::access::Verdict::Allowed
            } else {
                crate::access::Verdict::Denied("local policy".into())
            })
        }
    }

    #[tonic::async_trait]
    impl crate::platform::Platform for LocalAuthority {
        async fn runtime(&self) -> Result<Box<dyn crate::platform::ContainerRuntime>> {
            anyhow::bail!("unused")
        }
        async fn identity(&self, sandbox: &Sandbox) -> Result<crate::platform::WorkloadIdentity> {
            Ok(crate::platform::WorkloadIdentity {
                namespace: sandbox.namespace.clone(),
                name: sandbox.name.clone(),
                uid: sandbox.uid.clone(),
                service_account: "local-worker".into(),
                subject: crate::access::Subject {
                    user: "unix:1001".into(),
                    uid: Some("1001".into()),
                    groups: vec![],
                    extra: None,
                },
                owner: Some(crate::store::Owner {
                    api_version: "local/v1".into(),
                    kind: "Unit".into(),
                    name: "real-workload".into(),
                    uid: "unit-id".into(),
                }),
            })
        }
        async fn fingerprint(
            &self,
            _: &Sandbox,
            _: &str,
            _: i32,
        ) -> Result<crate::node::fingerprint::Fingerprint> {
            anyhow::bail!("unused")
        }
        async fn gpus(&self, _: &Sandbox, _: &str) -> Result<Vec<crate::cuda::GpuUuid>> {
            anyhow::bail!("unused")
        }
        #[cfg(feature = "nixl")]
        async fn node_labels(&self, _: &str) -> Result<std::collections::BTreeMap<String, String>> {
            anyhow::bail!("unused")
        }
        fn authorizer(&self) -> Result<Arc<dyn crate::access::Authorizer>> {
            Ok(Arc::new(Self {
                allowed: self.allowed,
            }))
        }
    }

    #[tokio::test]
    async fn checkpoint_authorization_accepts_a_platform_principal_and_preserves_denial() {
        let sandbox = sandbox(&[
            ("snapshot.llm-d.ai/workload", "spoofed-label"),
            ("pod-template-hash", "abc"),
        ]);
        let dir = std::env::temp_dir().join(format!(
            "snapshotd-local-authority-{}",
            uuid::Uuid::new_v4()
        ));
        let mut node = node(&dir, environment());
        for allowed in [true, false] {
            node.platform = Arc::new(LocalAuthority { allowed });
            let result = super::authorize(&node, &sandbox).await;
            if allowed {
                let (revision, identity) = result.unwrap();
                assert_eq!(revision.to_string(), "serving/real-workload/abc");
                assert_eq!(identity.service_account, "local-worker");
                assert_eq!(identity.owner.unwrap().uid, "unit-id");
            } else {
                assert!(result.unwrap_err().to_string().contains("unix:1001"));
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn authorization_uses_api_identity_and_fails_closed() {
        use http_body_util::{BodyExt, Full};
        use hyper::{Request, Response, body::Bytes};
        use serde_json::json;

        let sandbox = sandbox(&[
            ("snapshot.llm-d.ai/workload", "spoofed-label"),
            ("pod-template-hash", "abc"),
        ]);
        let dir = std::env::temp_dir().join(format!("snapshotd-authz-{}", std::process::id()));
        let mut node = node(&dir, environment());
        assert!(super::authorize(&node, &sandbox).await.is_err());
        for (allowed, unavailable, replaced) in [
            (true, false, false),
            (false, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            let service = tower::service_fn(
                move |request: Request<kube::client::Body>| async move {
                    if unavailable {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::ConnectionRefused,
                            "API down",
                        ));
                    }
                    let response = match request.uri().path() {
                        "/api/v1/namespaces/serving/pods/pod" => json!({
                            "apiVersion":"v1", "kind":"Pod",
                            "metadata":{"name":"pod", "namespace":"serving",
                                "uid": if replaced { "new-pod" } else { "uid" },
                                "ownerReferences":[{"apiVersion":"apps/v1", "kind":"Deployment",
                                    "name":"real-workload", "uid":"owner-uid", "controller":true}]},
                            "spec":{"containers":[], "serviceAccountName":"workload-sa"}
                        }),
                        "/apis/apps/v1/namespaces/serving/deployments/real-workload" => json!({
                            "apiVersion":"meta.k8s.io/v1", "kind":"PartialObjectMetadata",
                            "metadata":{"name":"real-workload", "uid":"owner-uid"}
                        }),
                        "/apis/authorization.k8s.io/v1/subjectaccessreviews" => {
                            let body = request.into_body().collect().await.unwrap().to_bytes();
                            let review: serde_json::Value = serde_json::from_slice(&body).unwrap();
                            assert_eq!(
                                review["spec"]["user"],
                                "system:serviceaccount:serving:workload-sa"
                            );
                            assert_eq!(
                                review["spec"]["resourceAttributes"]["name"],
                                "real-workload"
                            );
                            assert_eq!(
                                review["spec"]["resourceAttributes"]["namespace"],
                                "serving"
                            );
                            json!({"apiVersion":"authorization.k8s.io/v1", "kind":"SubjectAccessReview",
                            "spec":review["spec"], "status":{"allowed":allowed}})
                        }
                        path => panic!("unexpected API path {path}"),
                    };
                    Ok(Response::new(Full::new(Bytes::from(response.to_string()))))
                },
            );
            node.platform = Arc::new(crate::platform::kubernetes::Kubernetes::new(
                Some(kube::Client::new(service, "serving")),
                PathBuf::new(),
                PathBuf::new(),
            ));
            let result = super::authorize(&node, &sandbox).await;
            if allowed && !unavailable && !replaced {
                let (revision, attestation) = result.unwrap();
                assert_eq!(revision.to_string(), "serving/real-workload/abc");
                assert_eq!(attestation.owner.unwrap().uid, "owner-uid");
                assert_eq!(attestation.service_account, "workload-sa");
            } else {
                assert!(
                    result.is_err(),
                    "denial, outage and UID replacement fail closed"
                );
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    fn pod(node: &Node) -> Pod {
        let endpoint = Endpoint {
            transport: Transport::Grpc,
            address: "127.0.0.1:50051".parse().unwrap(),
        };
        Pod::new(
            HostPid(std::process::id() as i32),
            endpoint,
            &node.args.pod,
            &[],
        )
        .unwrap()
    }

    async fn failed_in(step: Step) -> anyhow::Error {
        step::run(step, async { Err::<(), _>(anyhow!("{step} broke")) })
            .await
            .unwrap_err()
    }

    fn revision_dir(dir: &std::path::Path) -> PathBuf {
        dir.join("serving/qwen/7b9f694bf8")
    }

    /// Hold a failure in `step` of `pod` against `image`, with what it logged.
    async fn fail(
        node: &Node,
        dir: &std::path::Path,
        pod: &str,
        image: ImageId,
        step: Step,
    ) -> String {
        let store =
            RevisionStore::open(dir, &"serving/qwen/7b9f694bf8".parse().unwrap(), pod).unwrap();
        let error = failed_in(step).await;
        let logged = Logged::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logged.clone())
            .with_ansi(false)
            .finish();
        let _default = tracing::subscriber::set_default(subscriber);
        hold_against(node, &self::pod(node), &store, image, &error).unwrap();
        logged.text()
    }

    #[tokio::test]
    async fn two_pods_failing_a_checkpoint_in_a_row_condemn_it() {
        let (dir, store) = fresh_store("condemn");
        let node = node(&dir, environment());
        let image = take(&store, &[], Some(environment()));
        let plan = |store: &RevisionStore| {
            Plan::choose(
                store.failed_before(),
                Image::of(store, &[], &node.environment).unwrap(),
                Ok(()),
                Recaptured::of(store, &node.environment).unwrap(),
            )
        };
        assert_eq!(plan(&store), Plan::Restore(image));

        let logged = fail(&node, &dir, "a", image, Step::CriuRestore).await;
        assert!(!logged.contains("condemned"), "{logged}");
        fail(&node, &dir, "a", image, Step::CudaRestore).await;
        assert!(store.image_ready(), "one pod failing twice counts once");
        fail(&node, &dir, "b", image, Step::VllmRestore).await;
        assert!(
            store.image_ready(),
            "a failure in vLLM restore does not count against the image"
        );
        let logged = fail(&node, &dir, "b", image, Step::CopySharedMemoryIn).await;
        assert!(
            logged.contains("condemned the node's checkpoint"),
            "{logged}"
        );
        assert!(logged.contains(&format!("image={image}")), "{logged}");
        assert!(logged.contains("pods=2"), "{logged}");
        assert!(!logged.contains("cold boot on this node"), "{logged}");
        let scraped = node.metrics.text().unwrap();
        assert!(
            scraped.contains(
                r#"snapshotd_condemned_images_total{namespace="serving",workload="qwen"} 1"#
            ),
            "{scraped}"
        );
        assert!(
            !scraped.contains("snapshotd_abandoned_revisions_total{"),
            "{scraped}"
        );

        assert!(!store.image_ready());
        assert_eq!(
            Image::of(&store, &[], &node.environment).unwrap(),
            Image::Absent
        );
        assert_eq!(
            node.classes
                .image_of(&"serving/qwen/7b9f694bf8".parse().unwrap()),
            None
        );
        assert_eq!(store.condemned().unwrap(), [image].into());
        let evidence = revision_dir(&dir).join(format!("condemned/{image}"));
        let kept = fs::read_to_string(evidence.join("restores")).unwrap();
        assert_eq!(kept.lines().count(), 4, "{kept}");
        assert!(kept.contains("\"step\":\"criu_restore\""), "{kept}");
        assert!(kept.contains("CRIU restore broke"), "{kept}");
        assert_eq!(
            Manifest::load(&evidence).unwrap().image,
            Some(image),
            "the condemned image's manifest is kept"
        );
        assert!(evidence.join("restore.log").is_file());
        assert!(!revision_dir(&dir).join("condemning-b").exists());

        assert_eq!(
            Recaptured::of(&store, &node.environment).unwrap(),
            Recaptured::Once
        );
        assert_eq!(plan(&store), Plan::Capture, "the next pod captures");
        assert!(
            fail(&node, &dir, "c", image, Step::CriuRestore)
                .await
                .is_empty(),
            "a pod still restoring the condemned image finds nothing more to do"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_recapture_condemned_again_ends_captures_until_the_environment_changes() {
        let (dir, store) = fresh_store("abandon");
        let node = node(&dir, environment());
        let plan = |store: &RevisionStore, environment: &Environment| {
            Plan::choose(
                store.failed_before(),
                Image::of(store, &[], environment).unwrap(),
                Ok(()),
                Recaptured::of(store, environment).unwrap(),
            )
        };

        let first = take(&store, &[], Some(environment()));
        fail(&node, &dir, "a", first, Step::CriuRestore).await;
        fail(&node, &dir, "b", first, Step::CriuRestore).await;
        assert_eq!(plan(&store, &node.environment), Plan::Capture);

        let second = take(&store, &[], Some(environment()));
        assert_eq!(plan(&store, &node.environment), Plan::Restore(second));
        fail(&node, &dir, "c", second, Step::CriuRestore).await;
        let logged = fail(&node, &dir, "d", second, Step::CuinterposeRestore).await;
        assert!(
            logged.contains("condemned the node's checkpoint"),
            "{logged}"
        );
        assert!(logged.contains("cold boot on this node"), "{logged}");
        let scraped = node.metrics.text().unwrap();
        for line in [
            r#"snapshotd_condemned_images_total{namespace="serving",workload="qwen"} 2"#,
            r#"snapshotd_abandoned_revisions_total{namespace="serving",workload="qwen"} 1"#,
        ] {
            assert!(scraped.contains(line), "no {line} in {scraped}");
        }
        assert_eq!(store.condemned().unwrap(), [first, second].into());
        assert_eq!(
            Recaptured::of(&store, &node.environment).unwrap(),
            Recaptured::Abandoned
        );
        assert!(
            matches!(plan(&store, &node.environment), Plan::ColdBoot(reason) if reason.contains("no more are taken")),
            "a revision whose recapture was condemned is not captured again"
        );

        let upgraded = with_driver("590.12");
        assert_eq!(
            plan(&store, &upgraded),
            Plan::Capture,
            "a new environment captures again"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_restore_that_works_resets_the_count_and_an_older_image_does_not_count() {
        let (dir, store) = fresh_store("reset");
        let node = node(&dir, environment());
        let old = ImageId::draw();
        fail(&node, &dir, "a", old, Step::CriuRestore).await;
        let image = take(&store, &[], Some(environment()));
        fail(&node, &dir, "b", image, Step::CriuRestore).await;
        assert!(
            store.image_ready(),
            "a failure of an older image does not count"
        );
        RevisionStore::open(&dir, &"serving/qwen/7b9f694bf8".parse().unwrap(), "c")
            .unwrap()
            .record_restored(image)
            .unwrap();
        fail(&node, &dir, "d", image, Step::CriuRestore).await;
        assert!(
            store.image_ready(),
            "a restore that worked resets the count"
        );
        fail(&node, &dir, "e", image, Step::CriuRestore).await;
        assert!(!store.image_ready());
        fs::remove_dir_all(dir).unwrap();
    }
}
