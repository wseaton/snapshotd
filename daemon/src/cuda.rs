//! CUDA process checkpoint through the driver API.
//!
//! The daemon calls `cuCheckpointProcess*` on host PIDs with the host's
//! `libcuda`, instead of running the `cuda-checkpoint` CLI inside the pod.
//! A multi-process job is suspended and resumed phase by phase, every
//! process in parallel within a phase:
//!
//! ```text
//! checkpoint: lock all ─► checkpoint all
//! restore:    restore all (GPU pairs) ─► unlock all
//! ```
use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::path::Path;
use std::str::FromStr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys::{
    CUcheckpointGpuPair, CUcheckpointLockArgs, CUcheckpointRestoreArgs, CUprocessState, CUresult,
    CUuuid,
};
use libloading::Library;
use nvml_wrapper::Nvml;
use procfs::process::Process;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use uuid::Uuid;

const LIBCUDA: &str = "libcuda.so.1";
const NVML: &str = "libnvidia-ml.so.1";

static DRIVER: Mutex<Option<&'static Driver>> = Mutex::new(None);

type Init = unsafe extern "C" fn(u32) -> CUresult;
type GetState = unsafe extern "C" fn(i32, *mut CUprocessState) -> CUresult;
type GetRestoreThreadId = unsafe extern "C" fn(i32, *mut i32) -> CUresult;
type Lock = unsafe extern "C" fn(i32, *mut CUcheckpointLockArgs) -> CUresult;
type Checkpoint = unsafe extern "C" fn(i32, *mut libc::c_void) -> CUresult;
type Restore = unsafe extern "C" fn(i32, *mut CUcheckpointRestoreArgs) -> CUresult;
type Unlock = unsafe extern "C" fn(i32, *mut libc::c_void) -> CUresult;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Running,
    Locked,
    Checkpointed,
    Failed,
}

/// Interface to the CUDA process checkpoint driver API.
/// Implemented by [`Driver`] for real GPUs and mocked in unit tests.
pub trait CudaBackend: Sync {
    fn state(&self, pid: i32) -> Result<CUprocessState>;
    fn is_cuda_process(&self, pid: i32) -> bool;
    fn lock(&self, pid: i32, timeout: Duration) -> Result<()>;
    fn checkpoint(&self, pid: i32) -> Result<()>;
    fn restore(&self, pid: i32, map: &GpuMap) -> Result<()>;
    fn unlock(&self, pid: i32) -> Result<()>;

    fn phase(&self, pid: i32) -> Result<Phase> {
        Ok(match self.state(pid)? {
            CUprocessState::CU_PROCESS_STATE_RUNNING => Phase::Running,
            CUprocessState::CU_PROCESS_STATE_LOCKED => Phase::Locked,
            CUprocessState::CU_PROCESS_STATE_CHECKPOINTED => Phase::Checkpointed,
            _ => Phase::Failed,
        })
    }
}

pub struct Driver {
    get_state: GetState,
    get_restore_thread_id: GetRestoreThreadId,
    lock: Lock,
    checkpoint: Checkpoint,
    restore: Restore,
    unlock: Unlock,
    _library: Library,
}

fn check(call: &str, pid: i32, result: CUresult) -> Result<()> {
    if result == CUresult::CUDA_SUCCESS {
        return Ok(());
    }
    let detail = if pid > 0 {
        match fs::read_to_string(format!("/proc/{pid}/comm")) {
            Ok(comm) => format!(" (comm={})", comm.trim()),
            Err(_) => " (process not found in /proc)".to_string(),
        }
    } else {
        String::new()
    };
    anyhow::bail!("{call} for pid {pid}{detail}: {result:?}");
}

impl Driver {
    /// Return the process-wide `libcuda.so.1` handle, loading and initializing
    /// it once on first use.
    pub fn global() -> Result<&'static Self> {
        let mut slot = DRIVER
            .lock()
            .map_err(|_| anyhow::anyhow!("CUDA driver lock poisoned"))?;
        if let Some(driver) = *slot {
            return Ok(driver);
        }
        let driver: &'static Self = Box::leak(Box::new(Self::load()?));
        *slot = Some(driver);
        Ok(driver)
    }

    pub fn load() -> Result<Self> {
        // SAFETY: libcuda's initializers have no preconditions.
        let library =
            unsafe { Library::new(LIBCUDA) }.with_context(|| format!("load {LIBCUDA}"))?;
        // SAFETY: each symbol is resolved with the signature cuda.h declares for it.
        unsafe {
            let init = *library.get::<Init>(b"cuInit\0")?;
            let driver = Self {
                get_state: *library.get(b"cuCheckpointProcessGetState\0")?,
                get_restore_thread_id: *library.get(b"cuCheckpointProcessGetRestoreThreadId\0")?,
                lock: *library.get(b"cuCheckpointProcessLock\0")?,
                checkpoint: *library.get(b"cuCheckpointProcessCheckpoint\0")?,
                restore: *library.get(b"cuCheckpointProcessRestore\0")?,
                unlock: *library.get(b"cuCheckpointProcessUnlock\0")?,
                _library: library,
            };
            check("cuInit", 0, init(0))?;
            Ok(driver)
        }
    }

    pub fn state(&self, pid: i32) -> Result<CUprocessState> {
        <Self as CudaBackend>::state(self, pid)
    }

    pub fn phase(&self, pid: i32) -> Result<Phase> {
        <Self as CudaBackend>::phase(self, pid)
    }

    pub fn is_cuda_process(&self, pid: i32) -> bool {
        <Self as CudaBackend>::is_cuda_process(self, pid)
    }
}

impl CudaBackend for Driver {
    fn state(&self, pid: i32) -> Result<CUprocessState> {
        let mut state = CUprocessState::CU_PROCESS_STATE_FAILED;
        // SAFETY: `state` is a valid out pointer.
        check("cuCheckpointProcessGetState", pid, unsafe {
            (self.get_state)(pid, &mut state)
        })?;
        Ok(state)
    }

    fn is_cuda_process(&self, pid: i32) -> bool {
        let mut tid = 0;
        // SAFETY: `tid` is a valid out pointer.
        let result = unsafe { (self.get_restore_thread_id)(pid, &mut tid) };
        result == CUresult::CUDA_SUCCESS
    }

    fn lock(&self, pid: i32, timeout: Duration) -> Result<()> {
        // SAFETY: the reserved fields must be zero.
        let mut args: CUcheckpointLockArgs = unsafe { std::mem::zeroed() };
        args.timeoutMs = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX);
        // SAFETY: `args` outlives the call.
        check("cuCheckpointProcessLock", pid, unsafe {
            (self.lock)(pid, &mut args)
        })
    }

    fn checkpoint(&self, pid: i32) -> Result<()> {
        // SAFETY: a null argument selects the defaults.
        check("cuCheckpointProcessCheckpoint", pid, unsafe {
            (self.checkpoint)(pid, std::ptr::null_mut())
        })
    }

    fn restore(&self, pid: i32, map: &GpuMap) -> Result<()> {
        let mut pairs: Vec<CUcheckpointGpuPair> = map.pairs().collect();
        // SAFETY: the reserved fields must be zero.
        let mut args: CUcheckpointRestoreArgs = unsafe { std::mem::zeroed() };
        let args_ptr = if pairs.is_empty() {
            std::ptr::null_mut()
        } else {
            args.gpuPairs = pairs.as_mut_ptr();
            args.gpuPairsCount = u32::try_from(pairs.len()).context("too many GPU pairs")?;
            &mut args as *mut CUcheckpointRestoreArgs
        };
        // SAFETY: `args` and `pairs` outlive the call.
        check("cuCheckpointProcessRestore", pid, unsafe {
            (self.restore)(pid, args_ptr)
        })
    }

    fn unlock(&self, pid: i32) -> Result<()> {
        // SAFETY: a null argument selects the defaults.
        check("cuCheckpointProcessUnlock", pid, unsafe {
            (self.unlock)(pid, std::ptr::null_mut())
        })
    }
}

/// Run `op` for every pid in parallel, returning `(succeeded_pids, failure_messages)`.
fn each_tracked(pids: &[i32], op: impl Fn(i32) -> Result<()> + Sync) -> (Vec<i32>, Vec<String>) {
    let outcomes: Vec<(i32, Result<()>)> = std::thread::scope(|scope| {
        let jobs: Vec<_> = pids
            .iter()
            .map(|&pid| {
                let op = &op;
                (pid, scope.spawn(move || op(pid)))
            })
            .collect();
        jobs.into_iter()
            .map(|(pid, job)| match job.join() {
                Ok(result) => (pid, result),
                Err(_) => (pid, Err(anyhow::anyhow!("checkpoint thread panicked"))),
            })
            .collect()
    });
    let mut succeeded = Vec::new();
    let mut failures = Vec::new();
    for (pid, result) in outcomes {
        match result {
            Ok(()) => succeeded.push(pid),
            Err(error) => failures.push(format!("{error:#}")),
        }
    }
    (succeeded, failures)
}

fn timed<T>(phase: &str, run: impl FnOnce() -> Result<T>) -> Result<T> {
    let start = Instant::now();
    let result = run()?;
    tracing::debug!(
        seconds = %format_args!("{:.3}", start.elapsed().as_secs_f64()),
        "CUDA {phase}"
    );
    Ok(result)
}

/// Lock all `pids`, then checkpoint all `pids`. On partial failure in either
/// phase, rolls back the processes that already transitioned so none are left
/// stranded in `Locked` or `Checkpointed`.
pub fn checkpoint_job(
    driver: &impl CudaBackend,
    pids: &[i32],
    lock_timeout: Duration,
) -> Result<()> {
    timed("lock", || {
        let (locked, failures) = each_tracked(pids, |pid| driver.lock(pid, lock_timeout));
        if !failures.is_empty() {
            if !locked.is_empty() {
                let (_, rollback_failures) = each_tracked(&locked, |pid| driver.unlock(pid));
                if !rollback_failures.is_empty() {
                    tracing::warn!(
                        errors = %rollback_failures.join("; "),
                        "CUDA lock rollback failed"
                    );
                }
            }
            ensure!(false, "{}", failures.join("; "));
        }
        Ok(())
    })?;
    timed("checkpoint", || {
        let (checkpointed, failures) = each_tracked(pids, |pid| driver.checkpoint(pid));
        if !failures.is_empty() {
            if !checkpointed.is_empty() {
                let identity = GpuMap::default();
                let (_, restore_failures) =
                    each_tracked(&checkpointed, |pid| driver.restore(pid, &identity));
                if !restore_failures.is_empty() {
                    tracing::warn!(
                        errors = %restore_failures.join("; "),
                        "CUDA checkpoint rollback restore failed"
                    );
                }
            }
            let (_, unlock_failures) = each_tracked(pids, |pid| driver.unlock(pid));
            if !unlock_failures.is_empty() {
                tracing::warn!(
                    errors = %unlock_failures.join("; "),
                    "CUDA checkpoint rollback unlock failed"
                );
            }
            ensure!(false, "{}", failures.join("; "));
        }
        Ok(())
    })
}

/// Restore all `pids` (optionally remapping GPUs), then unlock all `pids`.
/// If `restore` fails for a subset of processes, re-checkpoints the ones that
/// succeeded so the job is not left torn.
pub fn restore_job(driver: &impl CudaBackend, pids: &[i32], map: &GpuMap) -> Result<()> {
    timed("restore", || {
        let (restored, failures) = each_tracked(pids, |pid| driver.restore(pid, map));
        if !failures.is_empty() {
            if !restored.is_empty() {
                let (_, rollback_failures) = each_tracked(&restored, |pid| driver.checkpoint(pid));
                if !rollback_failures.is_empty() {
                    tracing::warn!(
                        errors = %rollback_failures.join("; "),
                        "CUDA restore rollback failed"
                    );
                }
            }
            ensure!(false, "{}", failures.join("; "));
        }
        Ok(())
    })?;
    timed("unlock", || {
        let (_, failures) = each_tracked(pids, |pid| driver.unlock(pid));
        ensure!(failures.is_empty(), "{}", failures.join("; "));
        Ok(())
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gpu {
    pub uuid: GpuUuid,
    /// Its device minor: the N of `/dev/nvidiaN`, and its place in the
    /// driver's enumeration.
    pub minor: u32,
}

pub fn nvml() -> Result<Nvml> {
    Nvml::builder()
        .lib_path(OsStr::new(NVML))
        .init()
        .with_context(|| format!("load {NVML}"))
}

/// Every GPU of this node, in the order the driver enumerates them.
pub fn node_gpus() -> Result<Vec<Gpu>> {
    let nvml = nvml()?;
    let mut gpus = (0..nvml.device_count().context("count the GPUs")?)
        .map(|index| {
            let device = nvml.device_by_index(index).context("open a GPU")?;
            Ok(Gpu {
                uuid: device.uuid().context("read a GPU's UUID")?.parse()?,
                minor: device.minor_number().context("read a GPU's minor")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    gpus.sort_by_key(|gpu| gpu.minor);
    Ok(gpus)
}

/// The GPUs named by `uuids`, picked from `node` and kept in its order.
pub fn pick(node: &[Gpu], uuids: &[GpuUuid]) -> Result<Vec<Gpu>> {
    for uuid in uuids {
        ensure!(
            node.iter().any(|gpu| gpu.uuid == *uuid),
            "the driver does not list {uuid}"
        );
    }
    Ok(node
        .iter()
        .filter(|gpu| uuids.contains(&gpu.uuid))
        .copied()
        .collect())
}

/// The children of every thread of `pid`.
pub fn children(pid: i32) -> Vec<i32> {
    let Ok(tasks) = Process::new(pid).and_then(|process| process.tasks()) else {
        return Vec::new();
    };
    tasks
        .flatten()
        .filter_map(|task| task.children().ok())
        .flatten()
        .filter_map(|child| i32::try_from(child).ok())
        .collect()
}

pub fn process_tree(root: i32) -> Vec<i32> {
    let mut pids = vec![root];
    let mut next = 0;
    while let Some(&pid) = pids.get(next) {
        next += 1;
        pids.extend(children(pid));
    }
    pids
}

/// Parse the unified cgroup v2 path (`0::<path>`) from `/proc/<pid>/cgroup`.
fn cgroup_v2_path(content: &str) -> Option<&str> {
    content
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
        .filter(|path| !path.is_empty() && path.starts_with('/'))
}

/// Parse a `cgroup.procs` listing, excluding `self_pid` so `snapshotd` never
/// returns itself when run inside the target container's cgroup.
fn parse_cgroup_procs(text: &str, root: i32, self_pid: i32) -> Option<Vec<i32>> {
    let pids: Vec<i32> = text
        .lines()
        .filter_map(|line| line.trim().parse::<i32>().ok())
        .filter(|&pid| pid != self_pid)
        .collect();
    if pids.contains(&root) {
        Some(pids)
    } else {
        None
    }
}

/// Read all PIDs in the same cgroup v2 as `root`, if accessible.
/// Unlike walking `/proc/<pid>/task/*/children`, reading `cgroup.procs` is
/// atomic with respect to thread creation and process forks.
fn cgroup_pids(root: i32) -> Option<Vec<i32>> {
    let cgroup = fs::read_to_string(format!("/proc/{root}/cgroup")).ok()?;
    let rel = cgroup_v2_path(&cgroup)?.trim_start_matches('/');
    let procs = Path::new("/sys/fs/cgroup").join(rel).join("cgroup.procs");
    let text = fs::read_to_string(procs).ok()?;
    parse_cgroup_procs(&text, root, std::process::id() as i32)
}

/// Return all PIDs belonging to `root`'s container: reads cgroup v2
/// `cgroup.procs` when available, falling back to [`process_tree`].
pub fn container_pids(root: i32) -> Vec<i32> {
    cgroup_pids(root).unwrap_or_else(|| process_tree(root))
}

/// A GPU UUID as `nvidia-smi` and `NVIDIA_VISIBLE_DEVICES` print it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuUuid(Uuid);

impl FromStr for GpuUuid {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        let raw = text
            .strip_prefix("GPU-")
            .with_context(|| format!("{text:?} is not a GPU UUID"))?;
        Ok(Self(
            Uuid::parse_str(raw).with_context(|| format!("{text:?}"))?,
        ))
    }
}

impl Serialize for GpuUuid {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for GpuUuid {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        String::deserialize(deserializer)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for GpuUuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GPU-{}", self.0.hyphenated())
    }
}

impl GpuUuid {
    fn cuuuid(self) -> CUuuid {
        CUuuid {
            bytes: self.0.into_bytes().map(|b| b as libc::c_char),
        }
    }
}

/// Complete and one-to-one over the visible GPUs, or empty.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuMap(Vec<(GpuUuid, GpuUuid)>);

impl GpuMap {
    /// Map `source[i]` to `target[i]`. On the node the checkpoint was taken
    /// on, the bijection over `visible` is completed with the displaced
    /// GPUs and every other GPU stays in place. For a checkpoint from
    /// another node, whose GPUs are not visible here, every visible GPU that
    /// is not a target maps to itself.
    pub fn new(source: &[GpuUuid], target: &[GpuUuid], visible: &[GpuUuid]) -> Result<Self> {
        ensure!(
            source.len() == target.len(),
            "{} source GPUs but {} target GPUs",
            source.len(),
            target.len()
        );
        let visible_set: BTreeSet<_> = visible.iter().copied().collect();
        for gpu in target {
            ensure!(visible_set.contains(gpu), "{gpu} is not visible");
        }
        ensure!(
            source.iter().collect::<BTreeSet<_>>().len() == source.len()
                && target.iter().collect::<BTreeSet<_>>().len() == target.len(),
            "duplicate GPU in the source or target list"
        );
        if source == target {
            return Ok(Self::default());
        }
        let local = source
            .iter()
            .filter(|gpu| visible_set.contains(gpu))
            .count();
        if local == 0 {
            let mut pairs: Vec<(GpuUuid, GpuUuid)> =
                source.iter().copied().zip(target.iter().copied()).collect();
            pairs.extend(
                visible_set
                    .iter()
                    .filter(|gpu| !target.contains(gpu))
                    .map(|&gpu| (gpu, gpu)),
            );
            return Ok(Self(pairs));
        }
        ensure!(
            local == source.len(),
            "some source GPUs are visible and some are not"
        );
        let mut pairs: Vec<(GpuUuid, GpuUuid)> =
            source.iter().copied().zip(target.iter().copied()).collect();
        let (unmoved, displaced): (Vec<GpuUuid>, Vec<GpuUuid>) = visible_set
            .iter()
            .filter(|gpu| !source.contains(gpu))
            .partition(|gpu| !target.contains(gpu));
        let freed = visible_set
            .iter()
            .filter(|gpu| source.contains(gpu) && !target.contains(gpu));
        pairs.extend(displaced.into_iter().zip(freed.copied()));
        pairs.extend(unmoved.into_iter().map(|gpu| (gpu, gpu)));
        pairs.sort();
        Ok(Self(pairs))
    }

    fn pairs(&self) -> impl Iterator<Item = CUcheckpointGpuPair> + '_ {
        self.0.iter().map(|&(old, new)| CUcheckpointGpuPair {
            oldUuid: old.cuuuid(),
            newUuid: new.cuuuid(),
        })
    }

    pub fn is_identity(&self) -> bool {
        self.0.iter().all(|(old, new)| old == new)
    }
}

impl fmt::Display for GpuMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pairs: Vec<String> = self
            .0
            .iter()
            .filter(|(old, new)| old != new)
            .map(|(old, new)| format!("{old}->{new}"))
            .collect();
        write!(f, "{}", pairs.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Mutex;
    use std::time::Duration;

    use anyhow::{Result, bail};
    use cudarc::driver::sys::CUprocessState;

    use crate::cuda::{
        CudaBackend, Gpu, GpuMap, GpuUuid, Phase, cgroup_v2_path, checkpoint_job, pick,
        process_tree, restore_job,
    };

    /// Stateful in-memory fake implementing [`CudaBackend`] with fault injection.
    struct FakeDriver {
        states: Mutex<BTreeMap<i32, CUprocessState>>,
        fail_lock: BTreeSet<i32>,
        fail_checkpoint: BTreeSet<i32>,
        fail_restore: BTreeSet<i32>,
    }

    impl FakeDriver {
        fn new(pids: &[i32], initial: CUprocessState) -> Self {
            Self {
                states: Mutex::new(pids.iter().map(|&pid| (pid, initial)).collect()),
                fail_lock: BTreeSet::new(),
                fail_checkpoint: BTreeSet::new(),
                fail_restore: BTreeSet::new(),
            }
        }

        fn states(&self) -> BTreeMap<i32, Phase> {
            let pids: Vec<i32> = self.states.lock().unwrap().keys().copied().collect();
            pids.into_iter()
                .map(|pid| (pid, self.phase(pid).unwrap()))
                .collect()
        }
    }

    impl CudaBackend for FakeDriver {
        fn state(&self, pid: i32) -> Result<CUprocessState> {
            self.states
                .lock()
                .unwrap()
                .get(&pid)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("unknown pid {pid}"))
        }

        fn is_cuda_process(&self, pid: i32) -> bool {
            self.states.lock().unwrap().contains_key(&pid)
        }

        fn lock(&self, pid: i32, _timeout: Duration) -> Result<()> {
            if self.fail_lock.contains(&pid) {
                bail!("injected lock failure for pid {pid}");
            }
            let mut states = self.states.lock().unwrap();
            let state = states.get_mut(&pid).unwrap();
            if *state != CUprocessState::CU_PROCESS_STATE_RUNNING {
                bail!("cannot lock pid {pid} in state {state:?}");
            }
            *state = CUprocessState::CU_PROCESS_STATE_LOCKED;
            Ok(())
        }

        fn checkpoint(&self, pid: i32) -> Result<()> {
            if self.fail_checkpoint.contains(&pid) {
                bail!("injected checkpoint failure for pid {pid}");
            }
            let mut states = self.states.lock().unwrap();
            let state = states.get_mut(&pid).unwrap();
            if *state != CUprocessState::CU_PROCESS_STATE_LOCKED {
                bail!("cannot checkpoint pid {pid} in state {state:?}");
            }
            *state = CUprocessState::CU_PROCESS_STATE_CHECKPOINTED;
            Ok(())
        }

        fn restore(&self, pid: i32, _map: &GpuMap) -> Result<()> {
            if self.fail_restore.contains(&pid) {
                bail!("injected restore failure for pid {pid}");
            }
            let mut states = self.states.lock().unwrap();
            let state = states.get_mut(&pid).unwrap();
            if *state != CUprocessState::CU_PROCESS_STATE_CHECKPOINTED {
                bail!("cannot restore pid {pid} in state {state:?}");
            }
            *state = CUprocessState::CU_PROCESS_STATE_LOCKED;
            Ok(())
        }

        fn unlock(&self, pid: i32) -> Result<()> {
            let mut states = self.states.lock().unwrap();
            let state = states.get_mut(&pid).unwrap();
            if *state != CUprocessState::CU_PROCESS_STATE_LOCKED {
                bail!("cannot unlock pid {pid} in state {state:?}");
            }
            *state = CUprocessState::CU_PROCESS_STATE_RUNNING;
            Ok(())
        }
    }

    #[test]
    fn checkpoint_and_restore_transition_all_ranks() {
        let pids = [10, 11, 12, 13];
        let driver = FakeDriver::new(&pids, CUprocessState::CU_PROCESS_STATE_RUNNING);
        checkpoint_job(&driver, &pids, Duration::from_secs(5)).unwrap();
        assert!(driver.states().values().all(|&p| p == Phase::Checkpointed));
        restore_job(&driver, &pids, &GpuMap::default()).unwrap();
        assert!(driver.states().values().all(|&p| p == Phase::Running));
    }

    #[test]
    fn partial_lock_failure_unlocks_already_locked_ranks() {
        let pids = [10, 11, 12, 13];
        let mut driver = FakeDriver::new(&pids, CUprocessState::CU_PROCESS_STATE_RUNNING);
        driver.fail_lock.insert(12);
        let err = checkpoint_job(&driver, &pids, Duration::from_secs(5)).unwrap_err();
        assert!(err.to_string().contains("pid 12"), "{err}");
        assert!(
            driver.states().values().all(|&p| p == Phase::Running),
            "locked ranks must be unlocked on rollback: {:?}",
            driver.states()
        );
    }

    #[test]
    fn partial_checkpoint_failure_restores_and_unlocks_all_ranks() {
        let pids = [10, 11, 12, 13];
        let mut driver = FakeDriver::new(&pids, CUprocessState::CU_PROCESS_STATE_RUNNING);
        driver.fail_checkpoint.insert(13);
        let err = checkpoint_job(&driver, &pids, Duration::from_secs(5)).unwrap_err();
        assert!(err.to_string().contains("pid 13"), "{err}");
        assert!(
            driver.states().values().all(|&p| p == Phase::Running),
            "all ranks must return to Running on rollback: {:?}",
            driver.states()
        );
    }

    #[test]
    fn partial_restore_failure_recheckpoints_restored_ranks() {
        let pids = [10, 11, 12, 13];
        let mut driver = FakeDriver::new(&pids, CUprocessState::CU_PROCESS_STATE_CHECKPOINTED);
        driver.fail_restore.insert(11);
        let err = restore_job(&driver, &pids, &GpuMap::default()).unwrap_err();
        assert!(err.to_string().contains("pid 11"), "{err}");
        assert!(
            driver.states().values().all(|&p| p == Phase::Checkpointed),
            "restored ranks must return to Checkpointed on rollback: {:?}",
            driver.states()
        );
    }

    #[test]
    fn cgroup_v2_path_parses_unified_hierarchy() {
        assert_eq!(
            cgroup_v2_path("0::/kubepods.slice/pod123/cri-containerd.scope\n"),
            Some("/kubepods.slice/pod123/cri-containerd.scope")
        );
        assert_eq!(cgroup_v2_path("1:name=systemd:/foo\n0::/\n"), Some("/"));
        assert_eq!(cgroup_v2_path("1:cpu:/foo\n"), None);
    }

    #[test]
    fn a_pods_gpus_come_back_in_the_nodes_order() {
        let all = gpus(4);
        let node: Vec<Gpu> = [(1, 0), (3, 2), (0, 5), (2, 7)]
            .map(|(index, minor)| Gpu {
                uuid: all[index],
                minor,
            })
            .to_vec();
        let picked = pick(&node, &[all[2], all[0], all[1]]).unwrap();
        assert_eq!(picked, [node[0], node[2], node[3]]);
        assert!(pick(&node[1..], &[all[1]]).is_err());
    }

    #[test]
    fn a_gpu_is_written_as_its_uuid_string() {
        let gpu = Gpu {
            uuid: gpus(1)[0],
            minor: 6,
        };
        let json = serde_json::to_string(&gpu).unwrap();
        assert_eq!(
            json,
            r#"{"uuid":"GPU-00000000-8867-7cb7-7ffd-202baf8a3566","minor":6}"#
        );
        assert_eq!(serde_json::from_str::<Gpu>(&json).unwrap(), gpu);
        assert!(serde_json::from_str::<Gpu>(r#"{"uuid":"0","minor":6}"#).is_err());
    }

    fn gpus(n: usize) -> Vec<GpuUuid> {
        (0..n)
            .map(|i| {
                format!("GPU-{i:08x}-8867-7cb7-7ffd-202baf8a3566")
                    .parse()
                    .unwrap()
            })
            .collect()
    }

    #[test]
    #[allow(
        clippy::unnecessary_cast,
        reason = "c_char is i8 on x86_64 and u8 on aarch64"
    )]
    fn gpu_uuid_round_trips_nvidia_smi_form() {
        let text = "GPU-461036bd-8867-7cb7-7ffd-202baf8a3566";
        let gpu: GpuUuid = text.parse().unwrap();
        assert_eq!(gpu.to_string(), text);
        assert_eq!(
            gpu.cuuuid().bytes.map(|b| b as u8)[..4],
            [0x46, 0x10, 0x36, 0xbd]
        );
        assert!(
            "461036bd-8867-7cb7-7ffd-202baf8a3566"
                .parse::<GpuUuid>()
                .is_err()
        );
        assert!("GPU-nothex".parse::<GpuUuid>().is_err());
    }

    #[test]
    fn same_gpus_need_no_map() {
        let all = gpus(8);
        let map = GpuMap::new(&all[0..2], &all[0..2], &all).unwrap();
        assert!(map.is_identity());
        assert_eq!(map.pairs().count(), 0);
    }

    #[test]
    fn disjoint_move_swaps_with_the_displaced_gpus() {
        let all = gpus(8);
        let map = GpuMap::new(&all[0..2], &all[2..4], &all).unwrap();
        assert_eq!(map.pairs().count(), 8);
        let moved: Vec<_> = map.0.iter().filter(|(o, n)| o != n).copied().collect();
        assert_eq!(
            moved,
            vec![
                (all[0], all[2]),
                (all[1], all[3]),
                (all[2], all[0]),
                (all[3], all[1])
            ]
        );
        assert_eq!(map.to_string().matches("->").count(), 4);
    }

    #[test]
    fn overlapping_move_stays_a_bijection() {
        let all = gpus(4);
        let map = GpuMap::new(&all[0..2], &all[1..3], &all).unwrap();
        let olds: std::collections::BTreeSet<_> = map.0.iter().map(|p| p.0).collect();
        let news: std::collections::BTreeSet<_> = map.0.iter().map(|p| p.1).collect();
        assert_eq!(olds.len(), 4);
        assert_eq!(news.len(), 4);
        assert!(map.0.contains(&(all[0], all[1])));
        assert!(map.0.contains(&(all[1], all[2])));
        assert!(map.0.contains(&(all[2], all[0])));
        assert!(map.0.contains(&(all[3], all[3])));
    }

    #[test]
    fn checkpoint_from_another_node_maps_onto_every_visible_gpu() {
        let here = gpus(4);
        let there: Vec<GpuUuid> = (0..4)
            .map(|i| {
                format!("GPU-{i:08x}-aaaa-bbbb-cccc-202baf8a3566")
                    .parse()
                    .unwrap()
            })
            .collect();
        let map = GpuMap::new(&there, &here, &here).unwrap();
        assert_eq!(map.pairs().count(), 4);
        for i in 0..4 {
            assert!(map.0.contains(&(there[i], here[i])));
        }
        assert!(!map.is_identity());

        let partial = GpuMap::new(&there[0..2], &here[1..3], &here).unwrap();
        assert_eq!(partial.pairs().count(), 4);
        assert!(partial.0.contains(&(there[0], here[1])));
        assert!(partial.0.contains(&(there[1], here[2])));
        assert!(partial.0.contains(&(here[0], here[0])));
        assert!(partial.0.contains(&(here[3], here[3])));
        assert!(GpuMap::new(&[there[0], here[1]], &here[2..4], &here).is_err());
    }

    #[test]
    fn rejects_bad_selections() {
        let all = gpus(4);
        let other = gpus(5);
        assert!(GpuMap::new(&all[0..2], &all[2..3], &all).is_err());
        assert!(GpuMap::new(&all[0..1], &other[4..5], &all).is_err());
        assert!(GpuMap::new(&[all[0], all[0]], &all[1..3], &all).is_err());
    }

    #[test]
    fn process_tree_finds_children_of_this_process() {
        let mut child = std::process::Command::new("sleep")
            .arg("5")
            .spawn()
            .unwrap();
        let child_pid = child.id() as i32;
        // The children files are unreliable while this process's own threads
        // come and go, which the parallel test harness does.
        let tree = (0..100)
            .map(|_| {
                std::thread::sleep(std::time::Duration::from_millis(10));
                process_tree(std::process::id() as i32)
            })
            .find(|tree| tree.contains(&child_pid))
            .unwrap_or_default();
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(tree.first(), Some(&(std::process::id() as i32)));
        assert!(tree.contains(&child_pid), "{tree:?}");
    }

    #[test]
    fn parse_cgroup_procs_excludes_self_pid() {
        let procs = "1\n17299\n17532\n21849\n";
        assert_eq!(
            parse_cgroup_procs(procs, 17299, 21849),
            Some(vec![1, 17299, 17532])
        );
        assert_eq!(parse_cgroup_procs(procs, 99999, 21849), None);
    }
}
