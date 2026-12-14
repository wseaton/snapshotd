//! The node agent API of llm-d-rl-time-slicing, served by this daemon, so
//! its orchestrator can take a job's GPUs away and give them back.
//!
//! ```text
//! orchestrator ── Status ─────────► every labelled job here: idle, running, saved
//!              ── Snapshot(job) ──► operation: CUDA lock and checkpoint,
//!                                   every process of the job's pods at once
//!              ── Restore(job) ───► operation: CUDA restore and unlock
//!              ── GetOperation ───► pending | complete | failed
//! ```
//!
//! A snapshot leaves the processes alive with their device memory in host
//! memory. A job's state is read from the driver and NVML each time it is
//! asked for: running while a process of it holds device memory, saved
//! while its processes are checkpointed, idle otherwise.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use nvml_wrapper::Nvml;
use nvml_wrapper::enums::device::UsedGpuMemory;
use tonic::{Request, Response, Status};
use tracing::{info, warn};
use uuid::Uuid;

use crate::access::{self, Authorizer, Subject};
use crate::cuda::{self, Driver, GpuMap, Phase};
use crate::metrics::{Action, Metrics, Outcome};
use crate::platform::Platform;

#[allow(clippy::all)]
pub mod pb {
    tonic::include_proto!("snapshot_agent.v1alpha1");
}

use pb::backend_config::Backend;
use pb::snapshot_agent_service_server::{SnapshotAgentService, SnapshotAgentServiceServer};
use pb::{JobState, OperationStatus};

#[derive(Clone, clap::Args)]
#[group(id = "timeslice")]
pub struct Args {
    /// Address to serve the time-slicing snapshot agent API on. Not served
    /// when unset.
    #[arg(long, env = "SNAPSHOTD_TIMESLICE_LISTEN")]
    timeslice_listen: Option<SocketAddr>,
    /// PEM certificate chain for the time-slice API (required when enabled).
    #[arg(long, env = "SNAPSHOTD_TIMESLICE_TLS_CERT")]
    timeslice_tls_cert: Option<PathBuf>,
    /// PEM private key for the time-slice API.
    #[arg(long, env = "SNAPSHOTD_TIMESLICE_TLS_KEY")]
    timeslice_tls_key: Option<PathBuf>,
    /// Pod label whose value is a time-sliced job's id.
    #[arg(
        long,
        env = "SNAPSHOTD_TIMESLICE_JOB_LABEL",
        default_value = "timeslice.io/job-id"
    )]
    timeslice_job_label: String,
    /// Seconds a job's processes may take to reach a point where the driver
    /// can checkpoint them.
    #[arg(long, env = "SNAPSHOTD_TIMESLICE_LOCK_TIMEOUT_S", default_value_t = 60)]
    timeslice_lock_timeout_s: u64,
    /// Finished operations kept for GetOperation.
    #[arg(long, env = "SNAPSHOTD_TIMESLICE_OPERATIONS", default_value_t = 1024)]
    timeslice_operations: usize,
}

impl Args {
    pub fn job_label(&self) -> &str {
        &self.timeslice_job_label
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Process {
    pid: i32,
    phase: Phase,
    device_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Seen {
    Idle,
    Running(Vec<i32>),
    Saved(Vec<i32>),
    /// Mixed checkpointed/running ranks, or a rank stuck in `Locked`/`Failed`.
    Torn,
}

impl Seen {
    /// Classify a job from its CUDA processes. Processes that loaded CUDA
    /// without allocating device memory are ignored, matching the upstream agent.
    fn of(processes: &[Process]) -> Self {
        let pids = |wanted: fn(&Process) -> bool| -> Vec<i32> {
            processes
                .iter()
                .filter(|process| wanted(process))
                .map(|process| process.pid)
                .collect()
        };
        let stuck = pids(|process| matches!(process.phase, Phase::Locked | Phase::Failed));
        let paused = pids(|process| process.phase == Phase::Checkpointed);
        let holding = pids(|process| process.phase == Phase::Running && process.device_bytes > 0);
        match (stuck.is_empty(), paused.is_empty(), holding.is_empty()) {
            (false, _, _) | (true, false, false) => Self::Torn,
            (true, false, true) => Self::Saved(paused),
            (true, true, false) => Self::Running(holding),
            (true, true, true) => Self::Idle,
        }
    }

    fn state(&self) -> JobState {
        match self {
            Self::Idle => JobState::Idle,
            Self::Running(_) => JobState::Running,
            Self::Saved(_) => JobState::Saved,
            Self::Torn => JobState::Faulted,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Step {
    Nothing,
    Pause(Vec<i32>),
    Resume(Vec<i32>),
}

fn step(action: Action, seen: Seen) -> Result<Step> {
    Ok(match (action, seen) {
        (_, Seen::Torn) => bail!("some of the job's processes are paused and some are not"),
        (Action::Snapshot, Seen::Running(pids)) => Step::Pause(pids),
        (Action::Restore, Seen::Saved(pids)) => Step::Resume(pids),
        (Action::Snapshot, Seen::Idle | Seen::Saved(_))
        | (Action::Restore, Seen::Idle | Seen::Running(_)) => Step::Nothing,
    })
}

struct Operation {
    job: String,
    started: Instant,
    /// Milliseconds it took and its error, once it has finished.
    finished: Option<(i64, Option<String>)>,
}

#[derive(Default)]
struct Book {
    busy: HashSet<String>,
    operations: HashMap<String, Operation>,
    finished: Vec<String>,
}

struct Agent {
    authorizer: Arc<dyn Authorizer>,
    platform: Arc<dyn Platform>,
    args: Args,
    nvml: Arc<Nvml>,
    metrics: Arc<Metrics>,
    book: Mutex<Book>,
}

/// Device memory by host PID, over every GPU of the node.
fn device_bytes(nvml: &Nvml) -> Result<HashMap<u32, u64>> {
    let mut bytes: HashMap<u32, u64> = HashMap::new();
    for index in 0..nvml.device_count().context("count the GPUs")? {
        let device = nvml.device_by_index(index).context("open a GPU")?;
        let processes = device
            .running_compute_processes()
            .context("list a GPU's processes")?;
        for process in processes {
            if let UsedGpuMemory::Used(used) = process.used_gpu_memory {
                *bytes.entry(process.pid).or_default() += used;
            }
        }
    }
    Ok(bytes)
}

fn accelerators(nvml: &Nvml) -> Result<Vec<pb::AcceleratorStatus>> {
    (0..nvml.device_count().context("count the GPUs")?)
        .map(|index| {
            let device = nvml.device_by_index(index).context("open a GPU")?;
            let memory = device.memory_info().context("read a GPU's memory")?;
            Ok(pb::AcceleratorStatus {
                id: device.uuid().context("read a GPU's UUID")?,
                memory_used_bytes: i64::try_from(memory.used).unwrap_or(i64::MAX),
                memory_total_bytes: i64::try_from(memory.total).unwrap_or(i64::MAX),
            })
        })
        .collect()
}

fn milliseconds(since: Instant) -> i64 {
    i64::try_from(since.elapsed().as_millis()).unwrap_or(i64::MAX)
}

impl Agent {
    fn book(&self) -> Result<MutexGuard<'_, Book>, Status> {
        self.book
            .lock()
            .map_err(|_| Status::internal("the agent's state is poisoned"))
    }

    async fn jobs(&self, namespace: &str) -> Result<BTreeMap<String, Seen>> {
        let label = &self.args.timeslice_job_label;
        let mut runtime = self.platform.runtime().await?;
        let mut roots: BTreeMap<String, Vec<i32>> = BTreeMap::new();
        for sandbox in runtime.sandboxes(label).await? {
            if sandbox.namespace != namespace {
                continue;
            }
            let Some(job) = sandbox.labels.get(label) else {
                continue;
            };
            roots
                .entry(format!("{namespace}/{job}"))
                .or_default()
                .extend(runtime.pids(&sandbox).await?);
        }
        let nvml = Arc::clone(&self.nvml);
        tokio::task::spawn_blocking(move || {
            let driver = Driver::global()?;
            let held = device_bytes(&nvml)?;
            roots
                .into_iter()
                .map(|(job, roots)| {
                    let pids: BTreeSet<i32> = roots
                        .into_iter()
                        .flat_map(cuda::container_pids)
                        .filter(|&pid| driver.is_cuda_process(pid))
                        .collect();
                    let processes = pids
                        .into_iter()
                        .map(|pid| {
                            Ok(Process {
                                pid,
                                phase: driver.phase(pid)?,
                                device_bytes: u32::try_from(pid)
                                    .ok()
                                    .and_then(|pid| held.get(&pid).copied())
                                    .unwrap_or(0),
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok((job, Seen::of(&processes)))
                })
                .collect()
        })
        .await
        .context("the process search panicked")?
    }

    async fn seen(&self, job: &str) -> Result<Seen> {
        let (namespace, _) = job.split_once('/').context("qualified job ID required")?;
        Ok(self
            .jobs(namespace)
            .await?
            .remove(job)
            .unwrap_or(Seen::Idle))
    }

    async fn run(&self, action: Action, job: &str) -> Result<()> {
        let lock = Duration::from_secs(self.args.timeslice_lock_timeout_s);
        let step = step(action, self.seen(job).await?)?;
        let pausing = matches!(step, Step::Pause(_));
        let done = tokio::task::spawn_blocking(move || match step {
            Step::Nothing => Ok(()),
            Step::Pause(pids) => cuda::checkpoint_job(Driver::global()?, &pids, lock),
            Step::Resume(pids) => cuda::restore_job(Driver::global()?, &pids, &GpuMap::default()),
        })
        .await
        .context("the driver call panicked")?;
        match done {
            Err(error) if pausing && self.seen(job).await? == Seen::Idle => {
                info!(job, error = %format_args!("{error:#}"), "the job exited while it was being paused");
                Ok(())
            }
            done => done,
        }
    }

    fn begin(self: &Arc<Self>, action: Action, job: String) -> Result<String, Status> {
        let id = Uuid::new_v4().to_string();
        let mut book = self.book()?;
        if !book.busy.insert(job.clone()) {
            return Err(Status::aborted(format!(
                "another operation on job {job} is running"
            )));
        }
        book.operations.insert(
            id.clone(),
            Operation {
                job: job.clone(),
                started: Instant::now(),
                finished: None,
            },
        );
        drop(book);
        let (agent, operation) = (Arc::clone(self), id.clone());
        tokio::spawn(async move {
            let outcome = agent.run(action, &job).await;
            agent.finish(action, &job, &operation, outcome);
        });
        Ok(id)
    }

    fn finish(&self, action: Action, job: &str, operation: &str, outcome: Result<()>) {
        let Ok(mut book) = self.book.lock() else {
            return;
        };
        book.busy.remove(job);
        let Some(entry) = book.operations.get_mut(operation) else {
            return;
        };
        let ms = milliseconds(entry.started);
        let error = outcome.err().map(|error| format!("{error:#}"));
        let how = if error.is_none() {
            Outcome::Complete
        } else {
            Outcome::Failed
        };
        self.metrics.operated(action, how, entry.started.elapsed());
        match &error {
            None => info!(job, ?action, ms, "time-slicing operation done"),
            Some(error) => warn!(job, ?action, ms, error, "time-slicing operation failed"),
        }
        entry.finished = Some((ms, error));
        book.finished.push(operation.to_string());
        while book.finished.len() > self.args.timeslice_operations {
            let oldest = book.finished.remove(0);
            book.operations.remove(&oldest);
        }
    }
}

fn supported(config: Option<&pb::BackendConfig>) -> Result<(), Status> {
    match config.and_then(|config| config.backend.as_ref()) {
        None => Ok(()),
        Some(Backend::Cuda(cuda)) if cuda.explicit_target.is_none() => Ok(()),
        Some(Backend::Cuda(_)) => Err(Status::invalid_argument(
            "explicit PIDs are not taken; the job's pods are found by their label",
        )),
        Some(_) => Err(Status::unimplemented(
            "this agent offers the cuda backend only",
        )),
    }
}

fn namespace(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 63
        && value
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        && value.as_bytes()[0].is_ascii_alphanumeric()
        && value.as_bytes()[value.len() - 1].is_ascii_alphanumeric()
}

fn named(job_id: String) -> Result<String, Status> {
    let valid = job_id.split_once('/').is_some_and(|(ns, job)| {
        namespace(ns)
            && !job.is_empty()
            && job.len() <= 63
            && job
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
            && job.as_bytes()[0].is_ascii_alphanumeric()
            && job.as_bytes()[job.len() - 1].is_ascii_alphanumeric()
    });
    if !valid {
        return Err(Status::invalid_argument(
            "job_id must be <namespace>/<job-label>",
        ));
    }
    Ok(job_id)
}

fn auth_error(error: access::AccessError) -> Status {
    match error {
        access::AccessError::Authentication(_) => {
            Status::unauthenticated("valid audience-bound bearer token required")
        }
        access::AccessError::Forbidden => Status::permission_denied("time-slice permission denied"),
        _ => Status::unavailable("authorization service unavailable"),
    }
}

impl Agent {
    async fn subject<T>(&self, request: &Request<T>) -> Result<Subject, Status> {
        let token = access::bearer(
            request
                .metadata()
                .get("authorization")
                .and_then(|v| v.to_str().ok()),
        )
        .map_err(auth_error)?;
        self.authorizer
            .authenticate(token, "snapshotd-timeslice")
            .await
            .map_err(auth_error)
    }
}

async fn permit(
    authorizer: &dyn Authorizer,
    subject: &Subject,
    job: &str,
    action: &str,
    verb: &str,
) -> Result<(), Status> {
    let (namespace, name) = job
        .split_once('/')
        .ok_or_else(|| Status::invalid_argument("qualified job ID required"))?;
    authorizer
        .require(
            subject,
            access::permission(namespace, "timeslicejobs", Some(action), Some(name), verb),
        )
        .await
        .map_err(auth_error)
}

struct Service(Arc<Agent>);

#[tonic::async_trait]
impl SnapshotAgentService for Service {
    async fn snapshot(
        &self,
        request: Request<pb::SnapshotRequest>,
    ) -> Result<Response<pb::SnapshotResponse>, Status> {
        let subject = self.0.subject(&request).await?;
        let request = request.into_inner();
        supported(request.backend_config.as_ref())?;
        let job = named(request.job_id)?;
        permit(
            self.0.authorizer.as_ref(),
            &subject,
            &job,
            "snapshot",
            "update",
        )
        .await?;
        info!(caller = %subject.user, %job, "authorized time-slice snapshot");
        let operation_id = self.0.begin(Action::Snapshot, job)?;
        Ok(Response::new(pb::SnapshotResponse { operation_id }))
    }

    async fn restore(
        &self,
        request: Request<pb::RestoreRequest>,
    ) -> Result<Response<pb::RestoreResponse>, Status> {
        let subject = self.0.subject(&request).await?;
        let request = request.into_inner();
        supported(request.backend_config.as_ref())?;
        let job = named(request.job_id)?;
        permit(
            self.0.authorizer.as_ref(),
            &subject,
            &job,
            "restore",
            "update",
        )
        .await?;
        info!(caller = %subject.user, %job, "authorized time-slice restore");
        let operation_id = self.0.begin(Action::Restore, job)?;
        Ok(Response::new(pb::RestoreResponse { operation_id }))
    }

    async fn get_operation(
        &self,
        request: Request<pb::GetOperationRequest>,
    ) -> Result<Response<pb::GetOperationResponse>, Status> {
        let subject = self.0.subject(&request).await?;
        let id = request.into_inner().operation_id;
        let job = self
            .0
            .book()?
            .operations
            .get(&id)
            .map(|op| op.job.clone())
            .ok_or_else(|| Status::not_found("operation not found"))?;
        permit(
            self.0.authorizer.as_ref(),
            &subject,
            &job,
            "operations",
            "get",
        )
        .await?;
        let book = self.0.book()?;
        let operation = book
            .operations
            .get(&id)
            .ok_or_else(|| Status::not_found(format!("no operation {id}")))?;
        let (status, elapsed_ms, error) = match &operation.finished {
            None => (
                OperationStatus::Pending,
                milliseconds(operation.started),
                None,
            ),
            Some((ms, None)) => (OperationStatus::Complete, *ms, None),
            Some((ms, error)) => (OperationStatus::Failed, *ms, error.clone()),
        };
        Ok(Response::new(pb::GetOperationResponse {
            status: status.into(),
            elapsed_ms,
            error,
            ..Default::default()
        }))
    }

    async fn status(
        &self,
        request: Request<pb::StatusRequest>,
    ) -> Result<Response<pb::StatusResponse>, Status> {
        let subject = self.0.subject(&request).await?;
        let ns = request
            .metadata()
            .get("x-snapshotd-namespace")
            .and_then(|v| v.to_str().ok())
            .filter(|v| namespace(v))
            .ok_or_else(|| Status::invalid_argument("x-snapshotd-namespace is required"))?;
        self.0
            .authorizer
            .require(
                &subject,
                access::permission(ns, "timeslicejobs", None, None, "list"),
            )
            .await
            .map_err(auth_error)?;
        let node_metrics = request
            .metadata()
            .get("x-snapshotd-node-metrics")
            .is_some_and(|v| v == "true");
        if node_metrics {
            self.0
                .authorizer
                .require(
                    &subject,
                    access::permission("", "timeslicenodes", None, None, "get"),
                )
                .await
                .map_err(auth_error)?;
        }
        let jobs = self
            .0
            .jobs(ns)
            .await
            .map_err(|error| Status::unavailable(format!("{error:#}")))?;
        let nvml = Arc::clone(&self.0.nvml);
        let accelerator_statuses = if node_metrics {
            tokio::task::spawn_blocking(move || accelerators(&nvml))
                .await
                .map_err(|_| Status::internal("reading the GPUs panicked"))?
                .map_err(|error| Status::unavailable(format!("{error:#}")))?
        } else {
            Vec::new()
        };
        let book = self.0.book()?;
        let job_statuses = jobs
            .into_iter()
            .map(|(job_id, seen)| {
                let state = if book.busy.contains(&job_id) {
                    JobState::Transitioning
                } else {
                    seen.state()
                };
                pb::JobStatus {
                    job_id,
                    state: state.into(),
                }
            })
            .collect();
        Ok(Response::new(pb::StatusResponse {
            job_statuses,
            accelerator_statuses,
        }))
    }

    type WorkloadChannelStream = tonic::codegen::BoxStream<pb::AgentCommand>;

    async fn workload_channel(
        &self,
        _: Request<tonic::Streaming<pb::WorkloadMessage>>,
    ) -> Result<Response<Self::WorkloadChannelStream>, Status> {
        Err(Status::unimplemented(
            "this agent offers the cuda backend only",
        ))
    }
}

pub async fn start(args: &Args, platform: Arc<dyn Platform>, metrics: Arc<Metrics>) -> Result<()> {
    let Some(address) = args.timeslice_listen else {
        return Ok(());
    };
    let cert = args
        .timeslice_tls_cert
        .as_ref()
        .context("time-slice TLS certificate is required")?;
    let key = args
        .timeslice_tls_key
        .as_ref()
        .context("time-slice TLS key is required")?;
    let tls =
        tonic::transport::ServerTlsConfig::new().identity(tonic::transport::Identity::from_pem(
            tokio::fs::read(cert)
                .await
                .context("read time-slice TLS certificate")?,
            tokio::fs::read(key)
                .await
                .context("read time-slice TLS key")?,
        ));
    let mut server = tonic::transport::Server::builder().tls_config(tls)?;
    let agent = Arc::new(Agent {
        authorizer: platform.authorizer()?,
        platform,
        args: args.clone(),
        nvml: Arc::new(cuda::nvml()?),
        metrics,
        book: Mutex::default(),
    });
    info!(%address, label = %args.timeslice_job_label, "serving the time-slicing agent API");
    tokio::spawn(async move {
        let (reporter, health) = tonic_health::server::health_reporter();
        reporter
            .set_serving::<SnapshotAgentServiceServer<Service>>()
            .await;
        let served = server
            .add_service(health)
            .add_service(SnapshotAgentServiceServer::new(Service(agent)))
            .serve(address)
            .await;
        if let Err(error) = served.map_err(|error| anyhow!(error)) {
            warn!(error = %format_args!("{error:#}"), "the time-slicing agent API stopped");
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::cuda::Phase;
    use crate::timeslice::{Process, Seen};

    const GIB: u64 = 1 << 30;

    fn process(pid: i32, phase: Phase, device_bytes: u64) -> Process {
        Process {
            pid,
            phase,
            device_bytes,
        }
    }

    #[test]
    fn a_job_runs_while_it_holds_device_memory_and_is_saved_while_paused() {
        let loaded = process(5, Phase::Running, 0);
        assert_eq!(Seen::of(&[]), Seen::Idle);
        assert_eq!(Seen::of(&[loaded]), Seen::Idle);
        assert_eq!(
            Seen::of(&[
                loaded,
                process(7, Phase::Running, GIB),
                process(9, Phase::Running, 1)
            ]),
            Seen::Running(vec![7, 9])
        );
        assert_eq!(
            Seen::of(&[
                loaded,
                process(7, Phase::Checkpointed, 0),
                process(9, Phase::Checkpointed, 0)
            ]),
            Seen::Saved(vec![7, 9])
        );
        assert_eq!(
            Seen::of(&[
                process(7, Phase::Running, GIB),
                process(9, Phase::Checkpointed, 0)
            ]),
            Seen::Torn
        );
        for stuck in [Phase::Locked, Phase::Failed] {
            assert_eq!(Seen::of(&[process(7, stuck, 0)]), Seen::Torn);
            assert_eq!(
                Seen::of(&[process(7, Phase::Running, GIB), process(9, stuck, 0)]),
                Seen::Torn
            );
        }
    }
    #[test]
    fn job_ids_cannot_cross_namespace_boundaries_or_address_arbitrary_pids() {
        for id in [
            "",
            "model",
            "/model",
            "tenant/",
            "tenant/model/extra",
            "../model",
            "tenant/../x",
            "Tenant/model",
            "tenant/model%2fother",
            "tenant/123/456",
        ] {
            assert!(super::named(id.into()).is_err(), "{id}");
        }
        assert_eq!(
            super::named("tenant-a/model_1.2".into()).unwrap(),
            "tenant-a/model_1.2"
        );
        assert_ne!(
            super::named("a/model".into()).unwrap(),
            super::named("b/model".into()).unwrap()
        );
    }
    #[tokio::test]
    async fn every_job_operation_checks_its_own_namespace_name_and_permission() {
        use http_body_util::{BodyExt, Full};
        use hyper::{Request, Response, body::Bytes};
        use serde_json::json;
        for (action, verb) in [
            ("snapshot", "update"),
            ("restore", "update"),
            ("operations", "get"),
        ] {
            for allowed in [true, false] {
                let service = tower::service_fn(
                    move |request: Request<kube::client::Body>| async move {
                        let bytes = request.into_body().collect().await.unwrap().to_bytes();
                        let review: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                        assert_eq!(
                            review["spec"]["resourceAttributes"],
                            json!({"group":"snapshot.llm-d.ai","namespace":"tenant-b","resource":"timeslicejobs","subresource":action,"name":"training","verb":verb})
                        );
                        Ok::<_, std::io::Error>(Response::new(Full::new(Bytes::from(serde_json::to_vec(&json!({
                        "apiVersion":"authorization.k8s.io/v1","kind":"SubjectAccessReview","spec":{},"status":{"allowed":allowed}
                    })).unwrap()))))
                    },
                );
                let client = kube::Client::new(service, "default");
                let result = super::permit(
                    &crate::platform::kubernetes::access::KubernetesAuthorizer(client),
                    &crate::platform::kubernetes::access::service_account(
                        "tenant-a",
                        "orchestrator",
                    ),
                    "tenant-b/training",
                    action,
                    verb,
                )
                .await;
                if allowed {
                    assert!(result.is_ok());
                } else {
                    assert_eq!(result.unwrap_err().code(), tonic::Code::PermissionDenied);
                }
            }
        }
    }

    #[tokio::test]
    async fn an_enabled_listener_requires_tls_before_loading_the_gpu_driver() {
        let args = super::Args {
            timeslice_listen: Some("127.0.0.1:9001".parse().unwrap()),
            timeslice_tls_cert: None,
            timeslice_tls_key: None,
            timeslice_job_label: "timeslice.io/job-id".into(),
            timeslice_lock_timeout_s: 60,
            timeslice_operations: 1024,
        };
        let error = super::start(
            &args,
            std::sync::Arc::new(crate::platform::kubernetes::Kubernetes::new(
                None,
                std::path::PathBuf::new(),
                std::path::PathBuf::new(),
            )),
            std::sync::Arc::new(crate::metrics::Metrics::default()),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("TLS certificate is required"));
    }
}
