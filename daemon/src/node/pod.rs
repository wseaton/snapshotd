use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, ensure};
use tokio::process::Command;
use tokio::time::Instant;
use tracing::{info, warn};

use crate::cuda::{self, Driver, Gpu, GpuMap, GpuUuid};
use crate::cuinterpose::{self, SharedMemory};
use crate::encrypt::{self, StoreKey};
use crate::metrics::Metrics;
use crate::node::environment::Environment;
use crate::node::layout::{CUINTERPOSE, IMAGE, TOOLS, WORK};
use crate::node::manifest::{ImageId, Manifest};
use crate::node::process::{self, HostPid, PodPid, blocking, copy_tree, copy_tree_bounded};
use crate::node::report::{self, gib, plain, seconds};
use crate::node::scratch::{self, PlainDirectory};
use crate::node::shim::ShimClient;
use crate::node::step::{self, Step};
use crate::node::{cache, criu};
use crate::store::{Attestation, Class, RESTORE_LOG_TAIL, RevisionKey, directory_bytes};
use crate::vllm::{Control, Endpoint, PauseMode};
use snapshotd_shim::SERVER_LOG;

#[derive(Clone, clap::Args)]
pub struct Options {
    /// Workload compilation-cache mount to preserve; must be a private emptyDir.
    #[arg(long, env = "SNAPSHOTD_CACHE_DIR")]
    cache_dir: Option<String>,
    /// Directory holding criu, its lib/ and its criu-plugins/.
    #[arg(long, env = "SNAPSHOTD_TOOLS_DIR")]
    pub tools_dir: PathBuf,
    /// Existing private host directory for decrypted restore images. When omitted,
    /// use the workload's /run/snapshotd/work filesystem. Mounts into the workload
    /// read-only; must be on a disk sized for a complete plaintext checkpoint.
    #[arg(long, env = "SNAPSHOTD_RESTORE_SCRATCH_DIR")]
    restore_scratch_dir: Option<PathBuf>,
    /// Free GiB to retain on the decrypted restore scratch filesystem.
    #[arg(
        long,
        env = "SNAPSHOTD_RESTORE_SCRATCH_MIN_FREE_GIB",
        default_value_t = 0
    )]
    restore_scratch_min_free_gib: u64,
    /// Seconds vLLM may take to prepare for a checkpoint, or to come back
    /// from one.
    #[arg(long, env = "SNAPSHOTD_LIFECYCLE_TIMEOUT_S", default_value_t = 900)]
    lifecycle_timeout_s: u64,
    /// How vLLM drains in-flight requests before a checkpoint.
    #[arg(
        long,
        env = "SNAPSHOTD_PREPARE_MODE",
        value_enum,
        default_value_t = PauseMode::Wait
    )]
    prepare_mode: PauseMode,
    /// Seconds a process may take to reach a point where the driver can
    /// checkpoint it.
    #[arg(long, env = "SNAPSHOTD_CUDA_LOCK_TIMEOUT_S", default_value_t = 60)]
    cuda_lock_timeout_s: u64,
    /// Seconds a dumped server may take to be reaped.
    #[arg(long, env = "SNAPSHOTD_REAP_TIMEOUT_S", default_value_t = 30)]
    reap_timeout_s: u64,
    /// Where a pod's PID counter is moved before a restore; above every PID
    /// a checkpoint holds.
    #[arg(long, env = "SNAPSHOTD_RESTORE_FIRST_PID", default_value_t = 4_000_000)]
    restore_first_pid: u32,
    /// Lines of the server's log repeated in the daemon's when a checkpoint
    /// or restore fails.
    #[arg(long, env = "SNAPSHOTD_SERVER_LOG_LINES", default_value_t = 12)]
    server_log_lines: usize,
}

impl Options {
    fn lifecycle_timeout(&self) -> Duration {
        Duration::from_secs(self.lifecycle_timeout_s)
    }
}

pub struct Pod {
    init: HostPid,
    control: Endpoint,
    options: Options,
    /// The pod's GPUs, in the driver's order.
    gpus: Vec<Gpu>,
    /// Every GPU the container can open.
    visible: Vec<GpuUuid>,
}

pub struct CaptureIdentity<'a> {
    pub environment: &'a Environment,
    pub attestation: &'a Attestation,
}

impl Pod {
    pub fn new(
        init: HostPid,
        control: Endpoint,
        options: &Options,
        allotted: &[GpuUuid],
    ) -> Result<Self> {
        let (gpus, visible) = if allotted.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let node = cuda::node_gpus()?;
            let visible = node
                .iter()
                .filter(|gpu| init.root(&format!("/dev/nvidia{}", gpu.minor)).exists())
                .map(|gpu| gpu.uuid)
                .collect();
            (cuda::pick(&node, allotted)?, visible)
        };
        Ok(Self {
            init,
            control,
            options: options.clone(),
            gpus,
            visible,
        })
    }

    pub fn cache_dir(&self) -> Option<&str> {
        self.options.cache_dir.as_deref()
    }

    pub fn init(&self) -> HostPid {
        self.init
    }

    pub fn address(&self) -> IpAddr {
        self.control.address.ip()
    }

    pub fn control(&self) -> Endpoint {
        self.control
    }

    pub fn gpus(&self) -> &[Gpu] {
        &self.gpus
    }

    pub fn visible_gpus(&self) -> usize {
        self.visible.len()
    }

    async fn mount(&self, source: &Path, target: &str) -> Result<()> {
        let exe = std::env::current_exe().context("this program's path")?;
        process::run(
            Command::new(exe)
                .arg("inject")
                .args(["--pid", &self.init.to_string()])
                .arg("--source")
                .arg(source)
                .args(["--target", target]),
            &format!("mount {} in the pod", source.display()),
        )
        .await
    }

    pub async fn mount_tools(&self) -> Result<()> {
        self.mount(&self.options.tools_dir, TOOLS).await
    }

    pub fn log_server_tail(&self) {
        let log = fs::read_to_string(self.init.root(SERVER_LOG)).unwrap_or_default();
        let lines: Vec<&str> = log.lines().collect();
        for line in &lines[lines.len().saturating_sub(self.options.server_log_lines)..] {
            warn!("server: {}", plain(line));
        }
    }

    fn restore_log(&self) -> PathBuf {
        self.init.root(&format!("{WORK}/restore.log"))
    }

    /// The end of CRIU's log of the last restore into this pod.
    pub fn restore_log_tail(&self) -> Vec<u8> {
        report::tail(&self.restore_log(), RESTORE_LOG_TAIL)
    }

    fn cuinterpose(&self) -> cuinterpose::Config {
        cuinterpose::Config {
            bundle_dir: self.options.tools_dir.join(CUINTERPOSE),
            socket_dir: self.init.root("/tmp"),
            loaded_from: Some(PathBuf::from(format!("{TOOLS}/{CUINTERPOSE}"))),
        }
    }

    async fn cuda_processes(&self, server: HostPid) -> Result<Vec<i32>> {
        if self.gpus.is_empty() {
            return Ok(Vec::new());
        }
        blocking(move || {
            let driver = Driver::global()?;
            Ok(cuda::container_pids(server.0)
                .into_iter()
                .filter(|&pid| driver.is_cuda_process(pid))
                .collect())
        })
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn checkpoint(
        &self,
        mut control: Control,
        shim: &mut ShimClient,
        root: PodPid,
        image: &Path,
        class: &Class,
        revision: &RevisionKey,
        identity: CaptureIdentity<'_>,
        metrics: &Metrics,
    ) -> Result<()> {
        let started = Instant::now();
        fs::create_dir_all(image.join("img"))
            .with_context(|| format!("create {}", image.display()))?;
        step::run_observed(
            Step::VllmPrepare,
            metrics,
            control.prepare(self.options.prepare_mode, self.options.lifecycle_timeout()),
        )
        .await?;
        drop(control);
        let server = self.init.child(root)?;
        let processes = self.cuda_processes(server).await?;
        shim.release().await?;
        if !processes.is_empty() {
            let (config, img, sharing) = (self.cuinterpose(), image.join("img"), processes.clone());
            step::run_observed(
                Step::CuinterposePrepare,
                metrics,
                blocking(move || {
                    match cuinterpose::prepare_checkpoint(&config, &img, &sharing)? {
                        SharedMemory::NotShared => {
                            info!("no CUDA memory is shared between processes");
                        }
                        SharedMemory::Prepared(manifest) => {
                            info!(processes = manifest.pids.len(), "shared CUDA memory saved");
                        }
                    }
                    Ok(())
                }),
            )
            .await?;
            let lock = Duration::from_secs(self.options.cuda_lock_timeout_s);
            step::run_observed(
                Step::CudaCheckpoint,
                metrics,
                blocking(move || cuda::checkpoint_job(Driver::global()?, &processes, lock)),
            )
            .await?;
        }
        self.mount(image, IMAGE).await?;
        fs::create_dir_all(self.init.root(WORK)).context("create the work directory")?;
        let log = self.init.root(&format!("{WORK}/dump.log"));
        step::run_observed(Step::CriuDump, metrics, async {
            let mut dump = criu::command(self.init, "dump");
            criu::dump_directory(&mut dump, &image.join("img"))?;
            criu::run(
                dump.args(["-t", &root.to_string()])
                    .args(["-W", WORK])
                    .args(["--ghost-limit", "1G", "-o", "dump.log"]),
                "criu dump",
                &log,
            )
            .await?;
            server
                .reaped(Duration::from_secs(self.options.reap_timeout_s))
                .await
        })
        .await?;
        step::run_observed(Step::CopySharedMemoryOut, metrics, async {
            let class_owned = class.clone();
            let rev_owned = revision.clone();
            let budget = blocking(move || class_owned.available_budget(&rev_owned)).await?;
            copy_tree_bounded(&self.init.root("/dev/shm"), &image.join("shm"), budget).await?;
            if let Some(path) = self.cache_dir() {
                let source = cache::directory(self.init, path)?;
                let class_owned = class.clone();
                let rev_owned = revision.clone();
                let budget = blocking(move || class_owned.available_budget(&rev_owned)).await?;
                cache::capture(&source, &image.join("cache.tar"), budget).await?;
            }
            fs::copy(self.init.root(SERVER_LOG), image.join("server.log"))
                .context("copy the server's log")?;
            fs::copy(&log, image.join("dump.log")).context("copy CRIU's log")?;
            Ok(())
        })
        .await?;
        Manifest {
            attestation: Some(identity.attestation.clone()),
            image: Some(ImageId::draw()),
            root,
            gpus: self.gpus.clone(),
            address: self.address(),
            environment: Some(identity.environment.clone()),
            encryption_key_id: None,
            cache_dir: self.options.cache_dir.clone(),
        }
        .save(image)?;
        info!(
            seconds = %seconds(started),
            gib = %gib(directory_bytes(image)),
            "checkpointed"
        );
        Ok(())
    }

    /// Put a server that prepared itself at startup into service.
    pub async fn resume(&self, mut control: Control, metrics: &Metrics) -> Result<()> {
        step::run_observed(
            Step::VllmRestore,
            metrics,
            control.restore(self.options.lifecycle_timeout()),
        )
        .await
    }

    pub async fn restore(
        &self,
        image: &Path,
        store_key: Option<&Arc<StoreKey>>,
        metrics: &Metrics,
    ) -> Result<PodPid> {
        let started = Instant::now();
        let manifest = Manifest::load(image)?;
        ensure!(
            manifest.cache_dir.as_deref() == self.cache_dir(),
            "checkpoint cache directory differs from daemon configuration"
        );
        fs::create_dir_all(self.init.root(WORK)).context("create the work directory")?;
        let mut _plain_guard = None;
        let (active_image, criu_img_dir) = if manifest.encryption_key_id.is_some() {
            let key = Arc::clone(store_key.ok_or_else(|| {
                anyhow!("checkpoint is encrypted but no store key is configured")
            })?);
            let parent = self
                .options
                .restore_scratch_dir
                .clone()
                .unwrap_or_else(|| self.init.root(WORK));
            let guard = Arc::new(PlainDirectory::create(&parent)?);
            let plain_host = guard.path().to_path_buf();
            _plain_guard = Some(Arc::clone(&guard));
            let src = image.to_path_buf();
            let dst = plain_host.clone();
            let reserve = self
                .options
                .restore_scratch_min_free_gib
                .saturating_mul(1 << 30);
            step::run_observed(
                Step::CriuRestore,
                metrics,
                blocking(move || {
                    // Keep cleanup alive through a cancelled async caller: a blocking
                    // decrypt worker must not recreate plaintext after guard removal.
                    let _worker_guard = guard;
                    let needed = scratch::image_bytes(&src)?
                        .checked_add(reserve)
                        .context("restore scratch size overflow")?;
                    crate::store::ensure_room(&parent, needed)?;
                    encrypt::unseal_dir(&src, &dst, &key)
                }),
            )
            .await?;
            let criu_path = if self.options.restore_scratch_dir.is_some() {
                format!("{IMAGE}/img")
            } else {
                // This path is already in the workload's own mount namespace.
                // open_tree cannot clone an overlay subtree through /proc/PID/root.
                format!(
                    "{WORK}/{}/img",
                    plain_host
                        .file_name()
                        .context("scratch name")?
                        .to_string_lossy()
                )
            };
            (plain_host, criu_path)
        } else {
            (image.to_path_buf(), format!("{IMAGE}/img"))
        };
        step::run_observed(Step::CopySharedMemoryIn, metrics, async {
            if let Some(path) = self.cache_dir() {
                let destination = cache::directory(self.init, path)?;
                let source = active_image.join("cache.tar");
                ensure!(source.is_file(), "checkpoint compilation cache is missing");
                cache::clear(&destination)?;
                cache::restore(&source, &destination).await?;
            }
            let shm = active_image.join("shm");
            if shm.is_dir() {
                copy_tree(&shm, &self.init.root("/dev/shm")).await?;
            }
            fs::copy(active_image.join("server.log"), self.init.root(SERVER_LOG))
                .context("put the server's log back")?;
            Ok(())
        })
        .await?;
        let mut restore = criu::command(self.init, "restore");
        if let Some(context) = self.init.selinux_context() {
            restore.args(["--lsm-profile", &format!("selinux:{context}")]);
        }
        if manifest.address != self.address() {
            info!(
                from = %manifest.address,
                to = %self.address(),
                "the pod address differs, sockets are remapped"
            );
            let map = format!("{WORK}/inet-remap.map");
            fs::write(
                self.init.root(&map),
                format!("{} {}\n", manifest.address, self.address()),
            )
            .context("write the address map")?;
            restore.env("SNAPSHOT_CRIU_INET_REMAP_FILE", map);
        }
        process::run(
            Command::new("nsenter")
                .args(["-t", &self.init.to_string(), "-p", "--", "sh", "-c"])
                .arg(format!(
                    "echo {} > /proc/sys/kernel/ns_last_pid",
                    self.options.restore_first_pid
                )),
            "move the pod's PID counter",
        )
        .await?;
        if manifest.encryption_key_id.is_none() || self.options.restore_scratch_dir.is_some() {
            self.mount(&active_image, IMAGE).await?;
        }
        step::run_observed(
            Step::CriuRestore,
            metrics,
            criu::run(
                restore.args(["-D", &criu_img_dir, "-W", WORK]).args([
                    "--restore-detached",
                    "-o",
                    "restore.log",
                ]),
                "criu restore",
                &self.restore_log(),
            ),
        )
        .await?;
        let server = self.init.child(manifest.root)?;
        let processes = self.cuda_processes(server).await?;
        if !processes.is_empty() {
            let uuids = |gpus: &[Gpu]| gpus.iter().map(|gpu| gpu.uuid).collect::<Vec<_>>();
            let map = GpuMap::new(&uuids(&manifest.gpus), &uuids(&self.gpus), &self.visible)?;
            if !map.is_identity() {
                let minors = |gpus: &[Gpu]| gpus.iter().map(|gpu| gpu.minor).collect::<Vec<_>>();
                info!(
                    from = ?minors(&manifest.gpus),
                    to = ?minors(&self.gpus),
                    "GPUs remapped, by device minor"
                );
            }
            step::run_observed(
                Step::CudaRestore,
                metrics,
                blocking(move || cuda::restore_job(Driver::global()?, &processes, &map)),
            )
            .await?;
            let (config, img) = (self.cuinterpose(), active_image.join("img"));
            step::run_observed(
                Step::CuinterposeRestore,
                metrics,
                blocking(move || match cuinterpose::Manifest::load(&img)? {
                    Some(manifest) => {
                        manifest.verify_libraries(&config)?;
                        cuinterpose::restore(&config, &img, &manifest)
                    }
                    None => Ok(()),
                }),
            )
            .await?;
        }
        step::run_observed(Step::VllmRestore, metrics, async {
            Control::connect(self.control)
                .await?
                .restore(self.options.lifecycle_timeout())
                .await
        })
        .await?;
        info!(seconds = %seconds(started), from = %image.display(), "restored");
        Ok(manifest.root)
    }
}
