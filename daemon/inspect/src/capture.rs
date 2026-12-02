//! Capture-time Host and CUDA/GPU metadata recorded into `<image>/capture.json`
//! while the processes are still live (before and immediately after
//! `cuda::checkpoint_job`).
//!
//! Kept deliberately small (a few KB) so it adds negligible latency to
//! checkpointing while giving the inspector ground-truth Host vs. GPU
//! separation that CRIU's post-checkpoint `pages-*.img` cannot reconstruct alone.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub const CAPTURE_FILE: &str = "capture.json";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CaptureMetadata {
    pub schema_version: u32,
    /// Wall-clock UNIX timestamp (seconds) when capture finished.
    #[serde(default)]
    pub captured_at_unix_s: u64,
    /// Physical GPUs allotted to the pod, enriched with NVML metadata.
    #[serde(default)]
    pub gpus: Vec<GpuDeviceInfo>,
    /// Per-CUDA-process metadata collected before and after `cuda::checkpoint_job`.
    #[serde(default)]
    pub cuda_processes: Vec<CudaProcessCapture>,
    /// Shared CUDA VMM/IPC allocations observed via `cuinterpose::inspect`.
    #[serde(default)]
    pub shared_allocations: Vec<CudaSharedAllocation>,
    /// Duration of each checkpoint phase in milliseconds.
    #[serde(default)]
    pub phases: Vec<CapturePhase>,
}

impl CaptureMetadata {
    pub const SCHEMA_VERSION: u32 = 1;

    pub fn path(image: &Path) -> PathBuf {
        image.join(CAPTURE_FILE)
    }

    pub fn save(&self, image: &Path) -> Result<()> {
        let path = Self::path(image);
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(&path, bytes).with_context(|| format!("write {}", path.display()))
    }

    pub fn load(image: &Path) -> Result<Option<Self>> {
        let path = Self::path(image);
        match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .with_context(|| format!("parse {}", path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub minor: u32,
    pub uuid: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub total_vram_bytes: u64,
    #[serde(default)]
    pub used_vram_bytes: u64,
    #[serde(default)]
    pub pci_bus_id: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuProcessAttachment {
    pub gpu_minor: u32,
    pub gpu_uuid: String,
    /// VRAM held by this process on this GPU right before `cuda::checkpoint_job`.
    pub vram_bytes: u64,
}

/// An anonymous host VMA that appeared or grew during `cuda::checkpoint_job`,
/// representing GPU state migrated into host RAM by the NVIDIA driver.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaStagedVma {
    pub start: u64,
    pub end: u64,
    pub delta_anon_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaProcessCapture {
    /// PID inside the pod's PID namespace (matches CRIU `pstree.img` / `mm-<pid>.img`).
    pub pod_pid: u32,
    /// Host PID at capture time (for cross-referencing host logs).
    pub host_pid: i32,
    #[serde(default)]
    pub comm: String,
    #[serde(default)]
    pub cmdline: String,
    /// GPUs this process was attached to before `cuda::checkpoint_job`.
    #[serde(default)]
    pub attachments: Vec<GpuProcessAttachment>,
    /// Anonymous host RSS right before `cuda::checkpoint_job`.
    pub host_anon_before_bytes: u64,
    /// Anonymous host RSS right after `cuda::checkpoint_job`.
    pub host_anon_after_bytes: u64,
    /// Specific VMAs that were created or grew during `cuda::checkpoint_job`.
    #[serde(default)]
    pub staged_vmas: Vec<CudaStagedVma>,
}

impl CudaProcessCapture {
    pub fn total_vram_bytes(&self) -> u64 {
        self.attachments.iter().map(|a| a.vram_bytes).sum()
    }

    pub fn cuda_checkpoint_host_delta_bytes(&self) -> u64 {
        self.host_anon_after_bytes
            .saturating_sub(self.host_anon_before_bytes)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaSharedAllocation {
    /// Human-readable kind (e.g. "VMM", "IPC", or debug representation).
    pub kind: String,
    pub size_bytes: u64,
    /// Namespace PIDs participating in this shared allocation.
    #[serde(default)]
    pub pids: Vec<u32>,
    #[serde(default)]
    pub description: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CapturePhase {
    pub name: String,
    /// Offset from start of `pod.checkpoint()` in milliseconds.
    pub start_ms: f64,
    pub duration_ms: f64,
}
