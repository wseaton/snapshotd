//! Prometheus metrics for daemon operations, store usage, and time-slicing.
use std::convert::Infallible;
use std::fmt::Write;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use std::time::Instant;

use anyhow::{Context, Result};
use http_body_util::Full;
use hyper::body::{Bytes, Incoming};
use hyper::header::CONTENT_TYPE;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use prometheus_client::encoding::text::encode;
use prometheus_client::encoding::{EncodeLabelSet, EncodeLabelValue, LabelValueEncoder};
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::{Histogram, exponential_buckets};
use prometheus_client::registry::Registry;
use tokio::net::TcpListener;
use tokio::time::sleep;
use tracing::{debug, info, warn};

use crate::store::{EvictionReason, Usage};

const OPENMETRICS: &str = "application/openmetrics-text; version=1.0.0; charset=utf-8";

macro_rules! label_values {
    ($($name:ident { $($(#[$meta:meta])* $variant:ident => $text:literal),+ $(,)? })+) => {$(
        #[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
        pub enum $name {
            $($(#[$meta])* $variant),+
        }

        impl EncodeLabelValue for $name {
            fn encode(&self, encoder: &mut LabelValueEncoder) -> Result<(), std::fmt::Error> {
                encoder.write_str(match self {
                    $(Self::$variant => $text),+
                })
            }
        }
    )+};
}

label_values! {
    How {
        Restore => "restore",
        ColdBoot => "cold_boot",
        Capture => "capture",
        StartedEarlier => "started_earlier",
    }
    Step {
        ColdBoot => "cold_boot",
        Checkpoint => "checkpoint",
        Restore => "restore",
        #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
        Pull => "pull",
    }
    Phase {
        VllmPrepare => "vllm_prepare",
        CuinterposePrepare => "cuinterpose_prepare",
        CudaCheckpoint => "cuda_checkpoint",
        CriuDump => "criu_dump",
        CopySharedMemoryOut => "copy_shared_memory_out",
        CopySharedMemoryIn => "copy_shared_memory_in",
        CriuRestore => "criu_restore",
        CudaRestore => "cuda_restore",
        CuinterposeRestore => "cuinterpose_restore",
        VllmRestore => "vllm_restore",
    }
    Direction {
        #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
        Send => "send",
        #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
        Receive => "receive",
    }
    PeerOutcome {
        #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
        Ok => "ok",
        #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
        Busy => "busy",
        #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
        NoImage => "no_image",
        #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
        Failed => "failed",
    }
    InFlightState {
        #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
        Pull => "pull",
        Capture => "capture",
        Restore => "restore",
        ColdBoot => "cold_boot",
    }
    Action {
        Snapshot => "snapshot",
        Restore => "restore",
    }
    Outcome {
        Complete => "complete",
        Failed => "failed",
    }
    EvictReason {
        NamespaceQuota => "namespace_quota",
        StoreQuota => "store_quota",
        LowSpace => "low_space",
    }
}

impl From<EvictionReason> for EvictReason {
    fn from(reason: EvictionReason) -> Self {
        match reason {
            EvictionReason::NamespaceQuota => Self::NamespaceQuota,
            EvictionReason::StoreQuota => Self::StoreQuota,
            EvictionReason::LowSpace => Self::LowSpace,
        }
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Phased {
    phase: Phase,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Directed {
    direction: Direction,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct PeerTransfer {
    direction: Direction,
    outcome: PeerOutcome,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct InFlight {
    state: InFlightState,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Workload {
    namespace: String,
    workload: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Served {
    namespace: String,
    workload: String,
    how: How,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Stepped {
    step: Step,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Stored {
    class: String,
    namespace: String,
    workload: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Class {
    class: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Evicted {
    class: String,
    reason: EvictReason,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct QuotaRefusal {
    class: String,
    namespace: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Operated {
    action: Action,
    outcome: Outcome,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct Acted {
    action: Action,
}

type Seconds<L> = Family<L, Histogram, fn() -> Histogram>;

/// 0.25 s to about 17 minutes.
fn seconds() -> Histogram {
    Histogram::new(exponential_buckets(0.25, 2.0, 13))
}

/// 50 ms to about 3.4 minutes, for fine-grained lifecycle phases and lane init.
fn subseconds() -> Histogram {
    Histogram::new(exponential_buckets(0.05, 2.0, 13))
}

pub struct Metrics {
    registry: Registry,
    reconciliation: Mutex<(bool, Instant)>,
    pods: Family<Served, Counter>,
    pod_failures: Family<Workload, Counter>,
    condemned_images: Family<Workload, Counter>,
    abandoned_revisions: Family<Workload, Counter>,
    in_flight_pods: Family<InFlight, Gauge>,
    step_seconds: Seconds<Stepped>,
    phase_seconds: Seconds<Phased>,
    phase_failures: Family<Phased, Counter>,
    peer_transfer_bytes: Family<Directed, Counter>,
    peer_transfers: Family<PeerTransfer, Counter>,
    peer_lanes_busy: Gauge,
    peer_lanes_total: Gauge,
    peer_lane_init_seconds: Histogram,
    store_bytes: Family<Stored, Gauge>,
    store_revisions: Family<Stored, Gauge>,
    store_free_bytes: Family<Class, Gauge>,
    store_limit_bytes: Family<Class, Gauge>,
    store_namespace_limit_bytes: Family<Class, Gauge>,
    swept_revisions: Family<Class, Counter>,
    swept_bytes: Family<Class, Counter>,
    evicted_revisions: Family<Evicted, Counter>,
    evicted_bytes: Family<Evicted, Counter>,
    quota_refusals: Family<QuotaRefusal, Counter>,
    timeslice_operations: Family<Operated, Counter>,
    timeslice_operation_seconds: Seconds<Acted>,
}

fn clamped(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

impl Default for Metrics {
    fn default() -> Self {
        let mut metrics = Self {
            registry: Registry::with_prefix("snapshotd"),
            reconciliation: Mutex::new((false, Instant::now())),
            pods: Family::default(),
            pod_failures: Family::default(),
            condemned_images: Family::default(),
            abandoned_revisions: Family::default(),
            in_flight_pods: Family::default(),
            step_seconds: Family::new_with_constructor(seconds),
            phase_seconds: Family::new_with_constructor(subseconds),
            phase_failures: Family::default(),
            peer_transfer_bytes: Family::default(),
            peer_transfers: Family::default(),
            peer_lanes_busy: Gauge::default(),
            peer_lanes_total: Gauge::default(),
            peer_lane_init_seconds: subseconds(),
            store_bytes: Family::default(),
            store_revisions: Family::default(),
            store_free_bytes: Family::default(),
            store_limit_bytes: Family::default(),
            store_namespace_limit_bytes: Family::default(),
            swept_revisions: Family::default(),
            swept_bytes: Family::default(),
            evicted_revisions: Family::default(),
            evicted_bytes: Family::default(),
            quota_refusals: Family::default(),
            timeslice_operations: Family::default(),
            timeslice_operation_seconds: Family::new_with_constructor(seconds),
        };
        let registry = &mut metrics.registry;
        registry.register(
            "pods",
            "Pods brought to serving, by how",
            metrics.pods.clone(),
        );
        registry.register(
            "pod_failures",
            "Attempts to bring a pod to serving that ended in an error",
            metrics.pod_failures.clone(),
        );
        registry.register(
            "condemned_images",
            "Checkpoints removed after pods failed to restore them in a row",
            metrics.condemned_images.clone(),
        );
        registry.register(
            "abandoned_revisions",
            "Revisions whose captures stopped on this node after a recapture was condemned",
            metrics.abandoned_revisions.clone(),
        );
        registry.register(
            "in_flight_pods",
            "Pods currently in a bring-up phase on this node",
            metrics.in_flight_pods.clone(),
        );
        registry.register(
            "step_seconds",
            "How long a cold boot, checkpoint, restore or pull took",
            metrics.step_seconds.clone(),
        );
        registry.register(
            "phase_seconds",
            "How long each checkpoint or restore sub-phase took",
            metrics.phase_seconds.clone(),
        );
        registry.register(
            "phase_failures",
            "Failures in each checkpoint or restore sub-phase",
            metrics.phase_failures.clone(),
        );
        registry.register(
            "peer_transfer_bytes",
            "Checkpoint bytes sent to or received from peer nodes",
            metrics.peer_transfer_bytes.clone(),
        );
        registry.register(
            "peer_transfers",
            "Peer checkpoint transfers by direction and outcome",
            metrics.peer_transfers.clone(),
        );
        registry.register(
            "peer_lanes_busy",
            "Peer RDMA transfer lanes currently in use",
            metrics.peer_lanes_busy.clone(),
        );
        registry.register(
            "peer_lanes_total",
            "Total configured peer RDMA transfer lanes",
            metrics.peer_lanes_total.clone(),
        );
        registry.register(
            "peer_lane_init_seconds",
            "Time taken to initialize and register a peer RDMA transfer lane",
            metrics.peer_lane_init_seconds.clone(),
        );
        registry.register(
            "store_bytes",
            "Bytes a workload's revisions hold in a store class",
            metrics.store_bytes.clone(),
        );
        registry.register(
            "store_revisions",
            "Revisions of a workload in a store class",
            metrics.store_revisions.clone(),
        );
        registry.register(
            "store_free_bytes",
            "Free bytes on a store class's filesystem",
            metrics.store_free_bytes.clone(),
        );
        registry.register(
            "store_limit_bytes",
            "Configured total byte cap for a store class (0 when unlimited)",
            metrics.store_limit_bytes.clone(),
        );
        registry.register(
            "store_namespace_limit_bytes",
            "Configured per-namespace byte cap for a store class (0 when unlimited)",
            metrics.store_namespace_limit_bytes.clone(),
        );
        registry.register(
            "swept_revisions",
            "Revisions removed for being unused past the class's retention",
            metrics.swept_revisions.clone(),
        );
        registry.register(
            "swept_bytes",
            "Bytes those revisions held",
            metrics.swept_bytes.clone(),
        );
        registry.register(
            "evicted_revisions",
            "Revisions evicted by LRU to enforce store quotas or free space",
            metrics.evicted_revisions.clone(),
        );
        registry.register(
            "evicted_bytes",
            "Bytes reclaimed by LRU eviction",
            metrics.evicted_bytes.clone(),
        );
        registry.register(
            "quota_refusals",
            "Checkpoints refused or dropped because store or namespace quota could not be met",
            metrics.quota_refusals.clone(),
        );
        registry.register(
            "timeslice_operations",
            "Time-slicing snapshots and restores, by outcome",
            metrics.timeslice_operations.clone(),
        );
        registry.register(
            "timeslice_operation_seconds",
            "How long a time-slicing snapshot or restore took",
            metrics.timeslice_operation_seconds.clone(),
        );
        metrics
    }
}

/// RAII guard that decrements an in-flight pod gauge on drop.
pub struct InFlightGuard<'a> {
    metrics: &'a Metrics,
    state: InFlightState,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.metrics
            .in_flight_pods
            .get_or_create(&InFlight { state: self.state })
            .dec();
    }
}

/// RAII guard that decrements `peer_lanes_busy` on drop.
#[cfg_attr(not(feature = "nixl"), allow(dead_code))]
pub struct LaneBusyGuard {
    metrics: Arc<Metrics>,
}

impl Drop for LaneBusyGuard {
    fn drop(&mut self) {
        self.metrics.peer_lanes_busy.dec();
    }
}

impl Metrics {
    pub fn set_ready(&self, ready: bool) {
        if let Ok(mut state) = self.reconciliation.lock() {
            *state = (ready, Instant::now());
        }
    }

    pub fn is_ready(&self) -> bool {
        self.reconciliation
            .lock()
            .is_ok_and(|state| state.0 && state.1.elapsed() < Duration::from_secs(60))
    }

    pub fn in_flight(&self, state: InFlightState) -> InFlightGuard<'_> {
        self.in_flight_pods.get_or_create(&InFlight { state }).inc();
        InFlightGuard {
            metrics: self,
            state,
        }
    }

    pub fn phase_completed(&self, phase: Phase, took: Duration) {
        self.phase_seconds
            .get_or_create(&Phased { phase })
            .observe(took.as_secs_f64());
    }

    pub fn phase_failed(&self, phase: Phase) {
        self.phase_failures.get_or_create(&Phased { phase }).inc();
    }

    #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
    pub fn set_peer_lanes_total(&self, count: usize) {
        self.peer_lanes_total.set(clamped(count as u64));
    }

    #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
    pub fn peer_lane_initialized(&self, took: Duration) {
        self.peer_lane_init_seconds.observe(took.as_secs_f64());
    }

    #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
    pub fn peer_lane_busy(self: &Arc<Self>) -> LaneBusyGuard {
        self.peer_lanes_busy.inc();
        LaneBusyGuard {
            metrics: Arc::clone(self),
        }
    }

    #[cfg_attr(not(feature = "nixl"), allow(dead_code))]
    pub fn peer_transfer(&self, direction: Direction, outcome: PeerOutcome, bytes: u64) {
        self.peer_transfers
            .get_or_create(&PeerTransfer { direction, outcome })
            .inc();
        if bytes > 0 {
            self.peer_transfer_bytes
                .get_or_create(&Directed { direction })
                .inc_by(bytes);
        }
    }

    pub fn served(&self, namespace: &str, workload: &str, how: How) {
        self.pods
            .get_or_create(&Served {
                namespace: namespace.to_string(),
                workload: workload.to_string(),
                how,
            })
            .inc();
    }

    pub fn failed(&self, namespace: &str, workload: &str) {
        self.pod_failures
            .get_or_create(&Workload {
                namespace: namespace.to_string(),
                workload: workload.to_string(),
            })
            .inc();
    }

    pub fn condemned(&self, namespace: &str, workload: &str) {
        self.condemned_images
            .get_or_create(&Workload {
                namespace: namespace.to_string(),
                workload: workload.to_string(),
            })
            .inc();
    }

    pub fn abandoned(&self, namespace: &str, workload: &str) {
        self.abandoned_revisions
            .get_or_create(&Workload {
                namespace: namespace.to_string(),
                workload: workload.to_string(),
            })
            .inc();
    }

    pub fn stepped(&self, step: Step, took: Duration) {
        self.step_seconds
            .get_or_create(&Stepped { step })
            .observe(took.as_secs_f64());
    }

    /// Replace what is known about the stores with a new look at each class:
    /// its name, what it holds and its free bytes.
    pub fn stored(&self, classes: &[(String, Vec<Usage>, u64)]) {
        for family in [&self.store_bytes, &self.store_revisions] {
            family.clear();
        }
        for (class, held, free_bytes) in classes {
            for usage in held {
                let stored = Stored {
                    class: class.clone(),
                    namespace: usage.namespace.clone(),
                    workload: usage.workload.clone(),
                };
                self.store_bytes
                    .get_or_create(&stored)
                    .set(clamped(usage.bytes));
                self.store_revisions
                    .get_or_create(&stored)
                    .set(clamped(usage.revisions));
            }
            self.store_free_bytes
                .get_or_create(&Class {
                    class: class.clone(),
                })
                .set(clamped(*free_bytes));
        }
    }

    pub fn swept(&self, class: &str, revisions: u64, bytes: u64) {
        let class = Class {
            class: class.to_string(),
        };
        self.swept_revisions.get_or_create(&class).inc_by(revisions);
        self.swept_bytes.get_or_create(&class).inc_by(bytes);
    }

    pub fn store_limits(
        &self,
        class: &str,
        store_limit: Option<u64>,
        namespace_limit: Option<u64>,
    ) {
        let label = Class {
            class: class.to_string(),
        };
        self.store_limit_bytes
            .get_or_create(&label)
            .set(clamped(store_limit.unwrap_or(0)));
        self.store_namespace_limit_bytes
            .get_or_create(&label)
            .set(clamped(namespace_limit.unwrap_or(0)));
    }

    pub fn evicted(&self, class: &str, reason: EvictionReason, revisions: u64, bytes: u64) {
        let label = Evicted {
            class: class.to_string(),
            reason: reason.into(),
        };
        self.evicted_revisions
            .get_or_create(&label)
            .inc_by(revisions);
        self.evicted_bytes.get_or_create(&label).inc_by(bytes);
    }

    pub fn quota_refused(&self, class: &str, namespace: &str) {
        self.quota_refusals
            .get_or_create(&QuotaRefusal {
                class: class.to_string(),
                namespace: namespace.to_string(),
            })
            .inc();
    }

    pub fn operated(&self, action: Action, outcome: Outcome, took: Duration) {
        self.timeslice_operations
            .get_or_create(&Operated { action, outcome })
            .inc();
        self.timeslice_operation_seconds
            .get_or_create(&Acted { action })
            .observe(took.as_secs_f64());
    }

    pub fn text(&self) -> Result<String> {
        let mut text = String::new();
        encode(&mut text, &self.registry).context("encode the metrics")?;
        Ok(text)
    }

    fn route(&self, path: &str) -> (StatusCode, &'static str, String) {
        match path {
            "/metrics" => match self.text() {
                Ok(text) => (StatusCode::OK, OPENMETRICS, text),
                Err(error) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "text/plain",
                    format!("{error:#}\n"),
                ),
            },
            "/healthz" => {
                if self
                    .reconciliation
                    .lock()
                    .is_ok_and(|state| state.1.elapsed() < Duration::from_secs(120))
                {
                    (StatusCode::OK, "text/plain", "ok\n".to_string())
                } else {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "text/plain",
                        "reconciliation stalled\n".to_string(),
                    )
                }
            }
            "/readyz" => {
                if self.is_ready() {
                    (StatusCode::OK, "text/plain", "ok\n".to_string())
                } else {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "text/plain",
                        "starting\n".to_string(),
                    )
                }
            }
            _ => (StatusCode::NOT_FOUND, "text/plain", String::new()),
        }
    }

    fn answer(&self, request: &Request<Incoming>) -> Response<Full<Bytes>> {
        let (status, kind, body) = self.route(request.uri().path());
        let mut response = Response::new(Full::new(Bytes::from(body)));
        *response.status_mut() = status;
        if let Ok(kind) = kind.parse() {
            response.headers_mut().insert(CONTENT_TYPE, kind);
        }
        response
    }
}

/// Serve `/metrics` in the background.
pub async fn start(address: SocketAddr, metrics: Arc<Metrics>) -> Result<()> {
    let listener = TcpListener::bind(address)
        .await
        .with_context(|| format!("listen on {address}"))?;
    info!(%address, "serving metrics");
    tokio::spawn(async move {
        loop {
            let stream = match listener.accept().await {
                Ok((stream, _)) => stream,
                Err(error) => {
                    warn!(%error, "could not accept a metrics connection");
                    sleep(Duration::from_secs(1)).await;
                    continue;
                }
            };
            let metrics = Arc::clone(&metrics);
            tokio::spawn(async move {
                let service = service_fn(move |request| {
                    let metrics = Arc::clone(&metrics);
                    async move { Ok::<_, Infallible>(metrics.answer(&request)) }
                });
                let served = hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service);
                if let Err(error) = served.await {
                    debug!(%error, "a metrics connection ended badly");
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use hyper::StatusCode;

    use crate::metrics::{
        Action, Direction, How, InFlightState, Metrics, Outcome, PeerOutcome, Phase, Step,
    };
    use crate::store::{EvictionReason, Usage};

    fn usage(namespace: &str, workload: &str, bytes: u64, revisions: u64) -> Usage {
        Usage {
            namespace: namespace.to_string(),
            workload: workload.to_string(),
            bytes,
            revisions,
        }
    }

    #[test]
    fn what_happened_is_written_in_the_prometheus_text_format() {
        let metrics = Metrics::default();
        metrics.served("serving", "qwen", How::Restore);
        metrics.served("serving", "qwen", How::Restore);
        metrics.served("serving", "qwen", How::ColdBoot);
        metrics.failed("serving", "qwen");
        metrics.condemned("serving", "qwen");
        metrics.condemned("serving", "qwen");
        metrics.abandoned("serving", "qwen");
        metrics.stepped(Step::Restore, Duration::from_secs(3));
        metrics.swept("default", 2, 4096);
        metrics.operated(Action::Snapshot, Outcome::Failed, Duration::from_secs(20));
        let text = metrics.text().unwrap();
        for line in [
            r#"snapshotd_pods_total{namespace="serving",workload="qwen",how="restore"} 2"#,
            r#"snapshotd_pods_total{namespace="serving",workload="qwen",how="cold_boot"} 1"#,
            r#"snapshotd_pod_failures_total{namespace="serving",workload="qwen"} 1"#,
            r#"snapshotd_condemned_images_total{namespace="serving",workload="qwen"} 2"#,
            r#"snapshotd_abandoned_revisions_total{namespace="serving",workload="qwen"} 1"#,
            r#"snapshotd_step_seconds_bucket{le="4.0",step="restore"} 1"#,
            r#"snapshotd_step_seconds_bucket{le="2.0",step="restore"} 0"#,
            r#"snapshotd_swept_revisions_total{class="default"} 2"#,
            r#"snapshotd_swept_bytes_total{class="default"} 4096"#,
            r#"snapshotd_timeslice_operations_total{action="snapshot",outcome="failed"} 1"#,
            r#"snapshotd_timeslice_operation_seconds_count{action="snapshot"} 1"#,
        ] {
            assert!(text.contains(line), "no {line:?} in:\n{text}");
        }
    }

    #[test]
    fn a_new_look_at_a_store_replaces_the_last() {
        let metrics = Metrics::default();
        let look = |held| {
            vec![
                ("default".to_string(), held, 70),
                ("shared".to_string(), vec![], 9),
            ]
        };
        metrics.stored(&look(vec![usage("serving", "qwen", 10, 2)]));
        metrics.stored(&look(vec![usage("serving", "glm", 30, 1)]));
        let text = metrics.text().unwrap();
        assert!(!text.contains(r#"workload="qwen""#), "{text}");
        for line in [
            r#"snapshotd_store_bytes{class="default",namespace="serving",workload="glm"} 30"#,
            r#"snapshotd_store_revisions{class="default",namespace="serving",workload="glm"} 1"#,
            r#"snapshotd_store_free_bytes{class="default"} 70"#,
            r#"snapshotd_store_free_bytes{class="shared"} 9"#,
        ] {
            assert!(text.contains(line), "no {line:?} in:\n{text}");
        }
    }

    #[test]
    fn phases_peers_in_flight_and_probes_are_reported() {
        let metrics = Arc::new(Metrics::default());
        assert_eq!(metrics.route("/healthz").0, StatusCode::OK);
        assert_eq!(metrics.route("/readyz").0, StatusCode::SERVICE_UNAVAILABLE);
        metrics.set_ready(true);
        assert_eq!(metrics.route("/readyz").0, StatusCode::OK);
        assert_eq!(metrics.route("/unknown").0, StatusCode::NOT_FOUND);

        metrics.phase_completed(Phase::CudaRestore, Duration::from_millis(420));
        metrics.phase_failed(Phase::CriuRestore);
        metrics.set_peer_lanes_total(2);
        metrics.peer_lane_initialized(Duration::from_millis(150));
        metrics.peer_transfer(Direction::Send, PeerOutcome::Ok, 1024);
        metrics.peer_transfer(Direction::Receive, PeerOutcome::Busy, 0);

        {
            let _in_flight = metrics.in_flight(InFlightState::Capture);
            let _lane = metrics.peer_lane_busy();
            let text = metrics.text().unwrap();
            assert!(text.contains(r#"snapshotd_in_flight_pods{state="capture"} 1"#));
            assert!(text.contains("snapshotd_peer_lanes_busy 1"));
        }

        let text = metrics.text().unwrap();
        for line in [
            r#"snapshotd_in_flight_pods{state="capture"} 0"#,
            "snapshotd_peer_lanes_busy 0",
            "snapshotd_peer_lanes_total 2",
            "snapshotd_peer_lane_init_seconds_count 1",
            r#"snapshotd_phase_seconds_count{phase="cuda_restore"} 1"#,
            r#"snapshotd_phase_failures_total{phase="criu_restore"} 1"#,
            r#"snapshotd_peer_transfer_bytes_total{direction="send"} 1024"#,
            r#"snapshotd_peer_transfers_total{direction="send",outcome="ok"} 1"#,
            r#"snapshotd_peer_transfers_total{direction="receive",outcome="busy"} 1"#,
        ] {
            assert!(text.contains(line), "no {line:?} in:\n{text}");
        }
    }

    #[test]
    fn store_limits_evictions_and_quota_refusals_are_reported() {
        let metrics = Metrics::default();
        metrics.store_limits("default", Some(2 << 30), Some(1 << 30));
        metrics.evicted("default", EvictionReason::NamespaceQuota, 2, 4096);
        metrics.evicted("default", EvictionReason::StoreQuota, 1, 2048);
        metrics.quota_refused("default", "serving");
        let text = metrics.text().unwrap();
        for line in [
            r#"snapshotd_store_limit_bytes{class="default"} 2147483648"#,
            r#"snapshotd_store_namespace_limit_bytes{class="default"} 1073741824"#,
            r#"snapshotd_evicted_revisions_total{class="default",reason="namespace_quota"} 2"#,
            r#"snapshotd_evicted_bytes_total{class="default",reason="namespace_quota"} 4096"#,
            r#"snapshotd_evicted_revisions_total{class="default",reason="store_quota"} 1"#,
            r#"snapshotd_evicted_bytes_total{class="default",reason="store_quota"} 2048"#,
            r#"snapshotd_quota_refusals_total{class="default",namespace="serving"} 1"#,
        ] {
            assert!(text.contains(line), "no {line:?} in:\n{text}");
        }
    }

    #[test]
    fn reconciliation_health_expires_and_failures_remove_readiness() {
        let metrics = Metrics::default();
        metrics.set_ready(true);
        *metrics.reconciliation.lock().unwrap() = (
            true,
            std::time::Instant::now() - std::time::Duration::from_secs(121),
        );
        assert_eq!(metrics.route("/readyz").0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(metrics.route("/healthz").0, StatusCode::SERVICE_UNAVAILABLE);
        metrics.set_ready(false);
        assert_eq!(metrics.route("/readyz").0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(metrics.route("/healthz").0, StatusCode::OK);
        metrics.set_ready(true);
        assert_eq!(metrics.route("/readyz").0, StatusCode::OK);
    }
}
