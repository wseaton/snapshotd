//! Best-effort capture-time collector for `<image>/capture.json`.
//!
//! Records ground-truth Host vs. GPU metadata around `cuda::checkpoint_job`:
//! - Per-GPU NVML device metadata and pre-checkpoint per-PID VRAM usage
//! - `cuinterpose::inspect()` shared CUDA allocation records
//! - Pre/post `cuda::checkpoint_job` `/proc/<pid>/smaps` anonymous deltas so
//!   the inspector can attribute `cuda-checkpoint`-staged VMAs back to GPU state
//! - Checkpoint phase timings
//!
//! Failures here are logged and ignored so telemetry never blocks a checkpoint.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use cuinterpose_protocol::Record;
use nvml_wrapper::enums::device::UsedGpuMemory;
use procfs::process::Process;
use snapshotd_inspect::capture::{
    CaptureMetadata, CapturePhase, CudaProcessCapture, CudaSharedAllocation, CudaStagedVma,
    GpuDeviceInfo, GpuProcessAttachment,
};
use tracing::warn;

use crate::cuda::{self, Gpu};
use crate::cuinterpose;

pub struct CaptureRecorder {
    started: Instant,
    gpus: Vec<GpuDeviceInfo>,
    processes: Vec<CudaProcessCapture>,
    pre_smaps: BTreeMap<i32, BTreeMap<(u64, u64), u64>>,
    shared_allocations: Vec<CudaSharedAllocation>,
    phases: Vec<CapturePhase>,
}

impl CaptureRecorder {
    pub fn new(started: Instant) -> Self {
        Self {
            started,
            gpus: Vec::new(),
            processes: Vec::new(),
            pre_smaps: BTreeMap::new(),
            shared_allocations: Vec::new(),
            phases: Vec::new(),
        }
    }

    pub fn record_phase(&mut self, name: &str, phase_start: Instant) {
        let start_ms = phase_start
            .saturating_duration_since(self.started)
            .as_secs_f64()
            * 1000.0;
        let duration_ms = phase_start.elapsed().as_secs_f64() * 1000.0;
        self.phases.push(CapturePhase {
            name: name.to_string(),
            start_ms,
            duration_ms,
        });
    }

    /// Collect NVML GPU/VRAM state, cuInterpose shared allocations, and pre-CUDA
    /// `/proc/<pid>/smaps` anonymous baselines before `cuda::checkpoint_job`.
    pub fn snapshot_pre_cuda(
        &mut self,
        pod_gpus: &[Gpu],
        cuda_host_pids: &[i32],
        cuinterpose_socket_dir: &Path,
    ) {
        let mut attachments_by_host_pid: BTreeMap<i32, Vec<GpuProcessAttachment>> = BTreeMap::new();

        if let Ok(nvml) = cuda::nvml() {
            for gpu in pod_gpus {
                let mut info = GpuDeviceInfo {
                    minor: gpu.minor,
                    uuid: gpu.uuid.to_string(),
                    ..GpuDeviceInfo::default()
                };
                if let Ok(device) = nvml.device_by_uuid(&info.uuid) {
                    if let Ok(name) = device.name() {
                        info.name = name;
                    }
                    if let Ok(mem) = device.memory_info() {
                        info.total_vram_bytes = mem.total;
                        info.used_vram_bytes = mem.used;
                    }
                    if let Ok(pci) = device.pci_info() {
                        info.pci_bus_id = pci.bus_id;
                    }
                    if let Ok(procs) = device.running_compute_processes() {
                        for p in procs {
                            let host_pid = p.pid as i32;
                            if !cuda_host_pids.contains(&host_pid) {
                                continue;
                            }
                            let vram_bytes = match p.used_gpu_memory {
                                UsedGpuMemory::Used(bytes) => bytes,
                                UsedGpuMemory::Unavailable => 0,
                            };
                            attachments_by_host_pid
                                .entry(host_pid)
                                .or_default()
                                .push(GpuProcessAttachment {
                                    gpu_minor: gpu.minor,
                                    gpu_uuid: info.uuid.clone(),
                                    vram_bytes,
                                });
                        }
                    }
                }
                self.gpus.push(info);
            }
        } else {
            for gpu in pod_gpus {
                self.gpus.push(GpuDeviceInfo {
                    minor: gpu.minor,
                    uuid: gpu.uuid.to_string(),
                    ..GpuDeviceInfo::default()
                });
            }
        }

        for &host_pid in cuda_host_pids {
            let pod_pid = cuinterpose::namespace_pid(host_pid)
                .map(u32::from)
                .unwrap_or(host_pid as u32);
            let comm = Process::new(host_pid)
                .and_then(|p| p.stat())
                .map(|s| s.comm)
                .unwrap_or_default();
            let cmdline = Process::new(host_pid)
                .and_then(|p| p.cmdline())
                .map(|parts| parts.join(" "))
                .unwrap_or_default();

            let smaps = read_anon_smaps(host_pid);
            let host_anon_before_bytes = smaps.values().copied().sum();
            self.pre_smaps.insert(host_pid, smaps);

            if let Ok(ns_pid) = cuinterpose::namespace_pid(host_pid)
                && cuinterpose_protocol::socket_path(cuinterpose_socket_dir, ns_pid).exists()
                && let Ok(records) = cuinterpose::inspect(cuinterpose_socket_dir, ns_pid)
            {
                for record in records {
                    match record {
                        Record::Allocation {
                            shared: true,
                            size,
                            ..
                        } => {
                            self.shared_allocations.push(CudaSharedAllocation {
                                kind: "Allocation".to_string(),
                                size_bytes: size,
                                pids: vec![pod_pid],
                                description: "cuInterpose shared CUDA allocation".to_string(),
                            });
                        }
                        Record::Multicast { .. } => {
                            self.shared_allocations.push(CudaSharedAllocation {
                                kind: "Multicast".to_string(),
                                size_bytes: 0,
                                pids: vec![pod_pid],
                                description: "cuInterpose multicast object".to_string(),
                            });
                        }
                        _ => {}
                    }
                }
            }

            self.processes.push(CudaProcessCapture {
                pod_pid,
                host_pid,
                comm,
                cmdline,
                attachments: attachments_by_host_pid.remove(&host_pid).unwrap_or_default(),
                host_anon_before_bytes,
                host_anon_after_bytes: host_anon_before_bytes,
                staged_vmas: Vec::new(),
            });
        }
    }

    /// Re-read `/proc/<pid>/smaps` right after `cuda::checkpoint_job` to find
    /// the anonymous host VMAs created or grown by the NVIDIA driver.
    pub fn snapshot_post_cuda(&mut self) {
        for proc in &mut self.processes {
            let after = read_anon_smaps(proc.host_pid);
            let before = self.pre_smaps.get(&proc.host_pid);
            proc.host_anon_after_bytes = after.values().copied().sum();
            let mut staged = Vec::new();
            for (&(start, end), &after_bytes) in &after {
                let before_bytes = before
                    .and_then(|map| map.get(&(start, end)).copied())
                    .unwrap_or(0);
                let delta = after_bytes.saturating_sub(before_bytes);
                if delta >= 4096 {
                    staged.push(CudaStagedVma {
                        start,
                        end,
                        delta_anon_bytes: delta,
                    });
                }
            }
            staged.sort_by_key(|a| std::cmp::Reverse(a.delta_anon_bytes));
            proc.staged_vmas = staged;
        }
    }

    pub fn save(self, image: &Path) {
        let captured_at_unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let meta = CaptureMetadata {
            schema_version: CaptureMetadata::SCHEMA_VERSION,
            captured_at_unix_s,
            gpus: self.gpus,
            cuda_processes: self.processes,
            shared_allocations: self.shared_allocations,
            phases: self.phases,
        };
        if let Err(error) = meta.save(image) {
            warn!(error = %format!("{error:#}"), "could not save capture.json inspect metadata");
        }
    }
}

fn read_anon_smaps(host_pid: i32) -> BTreeMap<(u64, u64), u64> {
    let mut out = BTreeMap::new();
    let Ok(smaps) = Process::new(host_pid).and_then(|p| p.smaps()) else {
        return out;
    };
    for map in smaps {
        let anon = map
            .extension
            .map
            .get("Anonymous")
            .copied()
            .unwrap_or(0);
        if anon > 0 {
            out.insert(map.address, anon);
        }
    }
    out
}
