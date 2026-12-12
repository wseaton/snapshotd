use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use tokio::process::Command;
use tokio::time::Instant;
use tracing::{info, warn};

use crate::cuda::{self, Driver, Gpu, GpuMap, GpuUuid};
use crate::cuinterpose::{self, SharedMemory};
use crate::encrypt::{self, StoreKey};
use crate::metrics::Metrics;
use crate::node::capture_meta::CaptureRecorder;
use crate::node::criu;
use crate::node::environment::Environment;
use crate::node::layout::{CUINTERPOSE, IMAGE, TOOLS, WORK};
use crate::node::manifest::{ImageId, Manifest};
use crate::node::process::{self, HostPid, PodPid, blocking, copy_tree, copy_tree_bounded};
use crate::node::report::{self, gib, plain, seconds};
use crate::node::shim::ShimClient;
use crate::node::step::{self, Step};
use crate::store::{Class, RESTORE_LOG_TAIL, RevisionKey, directory_bytes};
use crate::vllm::{Control, Endpoint, PauseMode};
use snapshotd_shim::SERVER_LOG;

#[derive(Clone, clap::Args)]
pub struct Options {
    /// Directory holding criu, its lib/ and its criu-plugins/.
    #[arg(long, env = "SNAPSHOTD_TOOLS_DIR")]
    pub tools_dir: PathBuf,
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
        environment: &Environment,
        metrics: &Metrics,
    ) -> Result<()> {
        let started = Instant::now();
        let mut recorder = CaptureRecorder::new(std::time::Instant::now());
        fs::create_dir_all(image.join("img"))
            .with_context(|| format!("create {}", image.display()))?;
        let phase_start = std::time::Instant::now();
        step::run_observed(
            Step::VllmPrepare,
            metrics,
            control.prepare(self.options.prepare_mode, self.options.lifecycle_timeout()),
        )
        .await?;
        recorder.record_phase("VllmPrepare", phase_start);
        drop(control);
        let server = self.init.child(root)?;
        let processes = self.cuda_processes(server).await?;
        shim.release().await?;
        if !processes.is_empty() {
            let (gpus_for_meta, procs_for_meta, sock_dir) = (
                self.gpus.clone(),
                processes.clone(),
                self.cuinterpose().socket_dir,
            );
            recorder = blocking(move || {
                recorder.snapshot_pre_cuda(&gpus_for_meta, &procs_for_meta, &sock_dir);
                Ok(recorder)
            })
            .await?;
            let (config, img, sharing) = (self.cuinterpose(), image.join("img"), processes.clone());
            let phase_start = std::time::Instant::now();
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
            recorder.record_phase("CuinterposePrepare", phase_start);
            let lock = Duration::from_secs(self.options.cuda_lock_timeout_s);
            let phase_start = std::time::Instant::now();
            step::run_observed(
                Step::CudaCheckpoint,
                metrics,
                blocking(move || cuda::checkpoint_job(Driver::global()?, &processes, lock)),
            )
            .await?;
            recorder.record_phase("CudaCheckpoint", phase_start);
            recorder = blocking(move || {
                recorder.snapshot_post_cuda();
                Ok(recorder)
            })
            .await?;
        }
        self.mount(image, IMAGE).await?;
        fs::create_dir_all(self.init.root(WORK)).context("create the work directory")?;
        let log = self.init.root(&format!("{WORK}/dump.log"));
        let phase_start = std::time::Instant::now();
        step::run_observed(Step::CriuDump, metrics, async {
            criu::run(
                criu::command(self.init, "dump")
                    .args(["-t", &root.to_string()])
                    .args(["-D", &format!("{IMAGE}/img"), "-W", WORK])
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
        recorder.record_phase("CriuDump", phase_start);
        let phase_start = std::time::Instant::now();
        step::run_observed(Step::CopySharedMemoryOut, metrics, async {
            let class_owned = class.clone();
            let rev_owned = revision.clone();
            let budget = blocking(move || class_owned.available_budget(&rev_owned)).await?;
            copy_tree_bounded(&self.init.root("/dev/shm"), &image.join("shm"), budget).await?;
            fs::copy(self.init.root(SERVER_LOG), image.join("server.log"))
                .context("copy the server's log")?;
            fs::copy(&log, image.join("dump.log")).context("copy CRIU's log")?;
            Ok(())
        })
        .await?;
        recorder.record_phase("CopySharedMemoryOut", phase_start);
        recorder.save(image);
        Manifest {
            image: Some(ImageId::draw()),
            root,
            gpus: self.gpus.clone(),
            address: self.address(),
            environment: Some(environment.clone()),
            encryption_key_id: None,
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
        struct PlainDirGuard(Option<PathBuf>);
        impl Drop for PlainDirGuard {
            fn drop(&mut self) {
                if let Some(dir) = self.0.take()
                    && let Err(error) = fs::remove_dir_all(&dir)
                {
                    warn!(
                        dir = %dir.display(),
                        %error,
                        "could not remove decrypted restore staging directory"
                    );
                }
            }
        }

        let started = Instant::now();
        let manifest = Manifest::load(image)?;
        fs::create_dir_all(self.init.root(WORK)).context("create the work directory")?;
        let mut _plain_guard = PlainDirGuard(None);
        let (active_image, criu_img_dir) = if manifest.encryption_key_id.is_some() {
            let key = Arc::clone(store_key.ok_or_else(|| {
                anyhow!("checkpoint is encrypted but no store key is configured")
            })?);
            let plain_host = self.init.root(&format!("{WORK}/plain"));
            let _ = fs::remove_dir_all(&plain_host);
            _plain_guard.0 = Some(plain_host.clone());
            let src = image.to_path_buf();
            let dst = plain_host.clone();
            step::run_observed(
                Step::CriuRestore,
                metrics,
                blocking(move || encrypt::unseal_dir(&src, &dst, &key)),
            )
            .await?;
            (plain_host, format!("{WORK}/plain/img"))
        } else {
            (image.to_path_buf(), format!("{IMAGE}/img"))
        };
        step::run_observed(Step::CopySharedMemoryIn, metrics, async {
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
        if manifest.encryption_key_id.is_none() {
            self.mount(image, IMAGE).await?;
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
