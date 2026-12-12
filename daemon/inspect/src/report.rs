//! Unified snapshot analyzer: combines `manifest.json`, `capture.json`,
//! `img/cuinterpose.json`, CRIU `img/*.img` protobufs, `shm/`, logs, and
//! store-level health into a compact, portable `SnapshotReport`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::capture::{
    CaptureMetadata, CapturePhase, CudaProcessCapture, CudaSharedAllocation, GpuDeviceInfo,
    GpuProcessAttachment,
};
use crate::criu::{
    self, CoreEntry, DumpStatsEntry, FdinfoEntry, FileEntry, MmEntry, MntEntry, PAGE_SIZE,
    PstreeEntry, RegFileEntry, RestoreStatsEntry, StatsEntry, TaskKobjIdsEntry, fd_types,
    vma_status,
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SnapshotReport {
    pub schema_version: u32,
    pub source_path: String,
    pub meta: SnapshotMeta,
    pub summary: MemorySummary,
    pub gpus: Vec<GpuSummary>,
    pub processes: Vec<ProcessReport>,
    pub shared_memory: SharedMemoryReport,
    pub mounts: Vec<MountReport>,
    pub timeline: TimelineReport,
    pub health: HealthReport,
    pub files: Vec<ImageFileEntry>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SnapshotMeta {
    pub image_id: Option<String>,
    pub root_pid: Option<u32>,
    pub address: Option<String>,
    pub captured_at_unix_s: Option<u64>,
    pub has_capture_metadata: bool,
    pub has_cuinterpose: bool,
    pub cuinterpose_pids: Vec<u32>,
    pub cuinterpose_libraries: BTreeMap<String, String>,
    pub environment: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MemorySummary {
    pub total_disk_bytes: u64,
    pub total_dumped_vma_bytes: u64,
    pub host_dumped_bytes: u64,
    pub gpu_dumped_bytes: u64,
    pub shared_dumped_bytes: u64,
    pub total_pre_checkpoint_vram_bytes: u64,
    pub host_anon_bytes: u64,
    pub host_heap_stack_bytes: u64,
    pub gpu_staged_bytes: u64,
    pub shared_memory_bytes: u64,
    pub dirty_library_bytes: u64,
    pub file_backed_bytes: u64,
    pub ghost_file_bytes: u64,
    pub shm_dir_bytes: u64,
    pub criu_metadata_bytes: u64,
    pub host_process_count: usize,
    pub cuda_process_count: usize,
    pub total_thread_count: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GpuSummary {
    pub minor: u32,
    pub uuid: String,
    pub name: String,
    pub total_vram_bytes: u64,
    pub used_vram_bytes: u64,
    pub pci_bus_id: String,
    pub cuinterpose_locked: bool,
    pub attached_processes: Vec<GpuAttachedProcess>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GpuAttachedProcess {
    pub pid: u32,
    pub comm: String,
    pub vram_bytes: u64,
    pub cuda_checkpoint_host_delta_bytes: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProcessReport {
    pub pid: u32,
    pub ppid: u32,
    pub pgid: u32,
    pub sid: u32,
    pub comm: String,
    pub cmdline: String,
    pub exe: String,
    pub thread_count: usize,
    pub is_cuda: bool,
    pub host: HostProcessReport,
    pub gpu: Option<GpuProcessReport>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HostProcessReport {
    pub total_dumped_bytes: u64,
    pub host_dumped_bytes: u64,
    pub gpu_dumped_bytes: u64,
    pub shared_dumped_bytes: u64,
    pub virtual_bytes: u64,
    pub pages_id: Option<u32>,
    pub vmas: Vec<VmaReport>,
    pub fds: Vec<FdReport>,
    pub ghost_files: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GpuProcessReport {
    /// `"capture"` when backed by `capture.json`, `"heuristic"` when inferred
    /// from `/dev/nvidia*` FDs/VMAs or `cuinterpose.json`.
    pub attribution_source: String,
    pub host_pid_at_capture: Option<i32>,
    pub attachments: Vec<GpuProcessAttachment>,
    pub total_vram_bytes: u64,
    pub host_anon_before_bytes: u64,
    pub host_anon_after_bytes: u64,
    pub cuda_checkpoint_host_delta_bytes: u64,
    pub staged_vma_bytes: u64,
    pub cuinterpose_participant: bool,
    pub nvidia_fds: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VmaReport {
    pub start: u64,
    pub end: u64,
    pub virtual_bytes: u64,
    pub dumped_bytes: u64,
    /// `"host"`, `"gpu"`, or `"shared"`
    pub domain: String,
    /// `"cuda-checkpoint"`, `"anon"`, `"heap"`, `"stack"`, `"shared-memory"`,
    /// `"dirty-library"`, `"file"`, `"nvidia-device"`, `"kernel"`
    pub category: String,
    pub perms: String,
    pub path: String,
    pub pages_id: Option<u32>,
    pub pages_offset: Option<u64>,
    pub in_parent: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FdReport {
    pub fd: u32,
    pub kind: String,
    pub target: String,
    pub is_nvidia: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SharedMemoryReport {
    pub shm_dir_bytes: u64,
    pub shm_files: Vec<ShmFileEntry>,
    pub cuda_shared_allocations: Vec<CudaSharedAllocation>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ShmFileEntry {
    pub path: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MountReport {
    pub mnt_id: u32,
    pub parent_mnt_id: u32,
    pub mountpoint: String,
    pub source: String,
    pub root: String,
    pub options: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TimelineReport {
    pub phases: Vec<CapturePhase>,
    pub criu_dump_stats: Option<CriuDumpStats>,
    pub criu_restore_stats: Option<CriuRestoreStats>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CriuDumpStats {
    pub freezing_time_us: u32,
    pub frozen_time_us: u32,
    pub memdump_time_us: u32,
    pub memwrite_time_us: u32,
    pub pages_scanned: u64,
    pub pages_skipped_parent: u64,
    pub pages_written: u64,
    pub pages_lazy: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CriuRestoreStats {
    pub pages_compared: u64,
    pub pages_skipped_cow: u64,
    pub forking_time_us: u32,
    pub restore_time_us: u32,
    pub pages_restored: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HealthReport {
    pub restores: Vec<String>,
    pub condemned: Vec<CondemnedEntry>,
    pub dump_log_tail: String,
    pub server_log_tail: String,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CondemnedEntry {
    pub image_id: String,
    pub summary: String,
    pub restore_log_tail: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ImageFileEntry {
    pub name: String,
    pub bytes: u64,
    pub kind: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PageProbe {
    pub pid: u32,
    pub start: u64,
    pub end: u64,
    pub pages_file: String,
    pub first_file_offset: u64,
    pub dumped_bytes: u64,
    pub sampled_bytes: u64,
    pub zero_pages: u64,
    pub non_zero_pages: u64,
    pub zero_page_ratio: f64,
    pub shannon_entropy: f64,
    pub strings: Vec<String>,
    pub hex_preview: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DiffReport {
    pub left_path: String,
    pub right_path: String,
    pub total_disk_delta: i64,
    pub host_dumped_delta: i64,
    pub gpu_dumped_delta: i64,
    pub shared_dumped_delta: i64,
    pub vram_delta: i64,
    pub process_diffs: Vec<ProcessDiff>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProcessDiff {
    pub pid: u32,
    pub comm: String,
    pub is_cuda: bool,
    pub status: String,
    pub host_delta: i64,
    pub gpu_delta: i64,
    pub total_delta: i64,
}

/// Raw JSON shape of `<image>/manifest.json` (parsed loosely so older or newer
/// fields never fail inspection).
#[derive(Debug, Default, Deserialize)]
struct RawManifest {
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    root: Option<u32>,
    #[serde(default)]
    gpus: Vec<RawGpu>,
    #[serde(default)]
    address: Option<String>,
    #[serde(default)]
    environment: Option<serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
struct RawGpu {
    uuid: String,
    minor: u32,
}

#[derive(Debug, Default, Deserialize)]
struct RawCuinterposeManifest {
    #[serde(default)]
    libraries: BTreeMap<String, String>,
    #[serde(default)]
    pids: Vec<u32>,
}

/// Resolve whether `input` is a JSON report, a revision dir (`<rev>`),
/// an image dir (`<rev>/image`), or a raw CRIU `img/` dir.
pub fn load_or_analyze(input: &Path) -> Result<(SnapshotReport, Option<PathBuf>)> {
    if input.is_file() {
        let bytes = fs::read(input).with_context(|| format!("read {}", input.display()))?;
        let report: SnapshotReport = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse SnapshotReport from {}", input.display()))?;
        return Ok((report, None));
    }
    let image_dir = resolve_image_dir(input)?;
    let report = analyze_dir(input, &image_dir)?;
    Ok((report, Some(image_dir)))
}

fn resolve_image_dir(input: &Path) -> Result<PathBuf> {
    if !input.exists() {
        bail!("{} does not exist", input.display());
    }
    if input.join("img").is_dir() || input.join("manifest.json").is_file() {
        return Ok(input.to_path_buf());
    }
    if input.join("image").is_dir() {
        return Ok(input.join("image"));
    }
    if input.join("pstree.img").is_file() {
        return Ok(input.to_path_buf());
    }
    bail!(
        "{} does not look like a snapshotd revision, image directory, or CRIU img directory",
        input.display()
    );
}

pub fn analyze_dir(original_input: &Path, image_dir: &Path) -> Result<SnapshotReport> {
    let img_dir = if image_dir.join("img").is_dir() {
        image_dir.join("img")
    } else {
        image_dir.to_path_buf()
    };

    let revision_dir = if image_dir.file_name().and_then(|n| n.to_str()) == Some("image") {
        image_dir.parent().map(Path::to_path_buf)
    } else if original_input.join("image").is_dir() {
        Some(original_input.to_path_buf())
    } else {
        None
    };

    // 1. Snapshotd manifest.json, capture.json, cuinterpose.json
    let manifest: Option<RawManifest> = read_json_optional(&image_dir.join("manifest.json"))?;
    let capture: Option<CaptureMetadata> = CaptureMetadata::load(image_dir)?;
    let cuinterpose: Option<RawCuinterposeManifest> =
        read_json_optional(&img_dir.join("cuinterpose.json"))?;

    let cuinterpose_pid_set: BTreeSet<u32> = cuinterpose
        .as_ref()
        .map(|c| c.pids.iter().copied().collect())
        .unwrap_or_default();

    // 2. Inventory of files in img/ and shm/
    let mut files = Vec::new();
    let mut ghost_file_bytes = 0u64;
    let mut criu_metadata_bytes = 0u64;
    if img_dir.is_dir() {
        for entry in
            fs::read_dir(&img_dir).with_context(|| format!("read {}", img_dir.display()))?
        {
            let entry = entry?;
            let meta = entry.metadata()?;
            if !meta.is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let bytes = meta.len();
            let kind = classify_img_file(&name);
            if kind == "ghost" {
                ghost_file_bytes += bytes;
            } else if kind != "pages" {
                criu_metadata_bytes += bytes;
            }
            files.push(ImageFileEntry {
                name,
                bytes,
                kind: kind.to_string(),
            });
        }
    }
    files.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));

    let mut shm_files = Vec::new();
    let mut shm_dir_bytes = 0u64;
    let shm_dir = image_dir.join("shm");
    if shm_dir.is_dir() {
        collect_tree_files(&shm_dir, &shm_dir, &mut shm_files)?;
        shm_dir_bytes = shm_files.iter().map(|f| f.bytes).sum();
        shm_files.sort_by_key(|a| std::cmp::Reverse(a.bytes));
    }

    // 3. Parse CRIU file tables (files.img, reg-files.img)
    let file_table = parse_file_table(&img_dir)?;

    // 4. Parse CRIU mounts (mountpoints-*.img)
    let mounts = parse_mounts(&img_dir)?;

    // 5. Parse CRIU stats-dump / stats-restore
    let criu_dump_stats = parse_stats_dump(&img_dir)?;
    let criu_restore_stats = parse_stats_restore(&img_dir)?;

    // 5b. Parse CRIU shmem pagemaps (pagemap-shmem-<shmid>.img)
    let shmem_dumped = parse_shmem_pagemaps(&img_dir)?;

    // 6. Parse CRIU process tree (pstree.img) + per-PID core, mm, pagemap, fdinfo
    let pstree: Vec<PstreeEntry> = criu::read_messages(&img_dir.join("pstree.img"))?;
    let capture_by_pid: BTreeMap<u32, &CudaProcessCapture> = capture
        .as_ref()
        .map(|c| c.cuda_processes.iter().map(|p| (p.pod_pid, p)).collect())
        .unwrap_or_default();

    let mut processes = Vec::new();
    for entry in &pstree {
        let pid = entry.pid;
        let comm = read_comm(&img_dir, pid);
        let mm = criu::read_messages::<MmEntry>(&img_dir.join(format!("mm-{pid}.img")))?
            .into_iter()
            .next();
        let exe = mm
            .as_ref()
            .and_then(|m| file_table.get(&m.exe_file_id))
            .map(|f| f.target.clone())
            .unwrap_or_default();

        // Read pagemap-<pid>.img and compute exact byte offsets in pages-<id>.img
        let pagemap = criu::read_pagemap(&img_dir.join(format!("pagemap-{pid}.img")))?;
        let (pages_id, page_runs) = match pagemap {
            Some((head, entries)) => (Some(head.pages_id), build_page_runs(&entries)),
            None => (None, Vec::new()),
        };

        // Read fdinfo-<pid>.img (or fdinfo-<ids_id>.img fallback)
        let fds = read_process_fds(&img_dir, pid, &file_table)?;
        let nvidia_fds: Vec<String> = fds
            .iter()
            .filter(|fd| fd.is_nvidia)
            .map(|fd| format!("fd {}: {}", fd.fd, fd.target))
            .collect();

        let cap = capture_by_pid.get(&pid).copied();
        let cuinterpose_participant = cuinterpose_pid_set.contains(&pid);

        // Build VMAs joined with pagemap dumped bytes, shmem pagemaps,
        // neighbor-based anonymous classification (.bss, glibc arenas, thread
        // stacks, JIT), and capture.json GPU staged VMAs.
        let mut vmas = Vec::new();
        let mut has_nvidia_vma = false;
        let mut has_cuda_driver_lib = false;
        let mut ghost_files = BTreeSet::new();
        if let Some(mm) = &mm {
            // Sort by start address so neighbor heuristics (.bss, guard pages,
            // glibc 64 MiB arenas, thread stacks) see exact adjacent VMAs.
            let mut sorted_vmas = mm.vmas.clone();
            sorted_vmas.sort_by_key(|v| v.start);
            let raw_paths: Vec<String> = sorted_vmas
                .iter()
                .map(|v| resolve_vma_path(v, &file_table))
                .collect();

            for (idx, vma) in sorted_vmas.iter().enumerate() {
                let mut path = raw_paths[idx].clone();
                if path.starts_with("/dev/nvidia") {
                    has_nvidia_vma = true;
                }
                if path.contains("libcuda.so") || path.contains("libnvidia-ptxjitcompiler") {
                    has_cuda_driver_lib = true;
                }
                if path.ends_with(" (deleted)") {
                    ghost_files.insert(path.clone());
                }
                let (mut dumped_bytes, first_offset, in_parent) =
                    vma_dumped_bytes(&page_runs, vma.start, vma.end);
                if dumped_bytes == 0
                    && vma.shmid != 0
                    && let Some(&shmem_bytes) = shmem_dumped.get(&vma.shmid)
                {
                    dumped_bytes = shmem_bytes.min(vma.end.saturating_sub(vma.start));
                }
                let is_cuda_staged = cap.is_some_and(|c| {
                    c.staged_vmas
                        .iter()
                        .any(|s| s.start < vma.end && s.end > vma.start)
                });
                let prev = idx
                    .checked_sub(1)
                    .map(|i| (&sorted_vmas[i], raw_paths[i].as_str()));
                let next = sorted_vmas
                    .get(idx + 1)
                    .map(|v| (v, raw_paths[idx + 1].as_str()));
                let (domain, category, refined_path) = classify_vma_refined(
                    vma,
                    &path,
                    mm.start_stack,
                    dumped_bytes,
                    is_cuda_staged,
                    prev,
                    next,
                );
                if let Some(better) = refined_path {
                    path = better;
                }
                vmas.push(VmaReport {
                    start: vma.start,
                    end: vma.end,
                    virtual_bytes: vma.end.saturating_sub(vma.start),
                    dumped_bytes,
                    domain: domain.to_string(),
                    category: category.to_string(),
                    perms: format_perms(vma.prot, vma.flags),
                    path,
                    pages_id,
                    pages_offset: first_offset,
                    in_parent,
                });
            }
        }
        vmas.sort_by(|a, b| {
            b.dumped_bytes
                .cmp(&a.dumped_bytes)
                .then_with(|| a.start.cmp(&b.start))
        });

        let is_cuda = cap.is_some()
            || cuinterpose_participant
            || !nvidia_fds.is_empty()
            || has_nvidia_vma
            || has_cuda_driver_lib;

        let total_dumped_bytes: u64 = vmas.iter().map(|v| v.dumped_bytes).sum();
        let staged_vma_bytes: u64 = vmas
            .iter()
            .filter(|v| v.domain == "gpu")
            .map(|v| v.dumped_bytes)
            .sum();
        let shared_dumped_bytes: u64 = vmas
            .iter()
            .filter(|v| v.domain == "shared")
            .map(|v| v.dumped_bytes)
            .sum();

        // If capture.json recorded a cuda-checkpoint host delta but no per-VMA
        // ranges overlapped, still attribute up to that delta in summary stats.
        let gpu_dumped_bytes = if staged_vma_bytes > 0 {
            staged_vma_bytes
        } else if let Some(c) = cap {
            c.cuda_checkpoint_host_delta_bytes().min(total_dumped_bytes)
        } else {
            0
        };
        let host_dumped_bytes = total_dumped_bytes
            .saturating_sub(gpu_dumped_bytes)
            .saturating_sub(shared_dumped_bytes);

        let virtual_bytes: u64 = vmas.iter().map(|v| v.virtual_bytes).sum();

        let gpu = if is_cuda {
            if let Some(c) = cap {
                Some(GpuProcessReport {
                    attribution_source: "capture".to_string(),
                    host_pid_at_capture: Some(c.host_pid),
                    attachments: c.attachments.clone(),
                    total_vram_bytes: c.total_vram_bytes(),
                    host_anon_before_bytes: c.host_anon_before_bytes,
                    host_anon_after_bytes: c.host_anon_after_bytes,
                    cuda_checkpoint_host_delta_bytes: c.cuda_checkpoint_host_delta_bytes(),
                    staged_vma_bytes,
                    cuinterpose_participant,
                    nvidia_fds,
                })
            } else {
                Some(GpuProcessReport {
                    attribution_source: "heuristic".to_string(),
                    host_pid_at_capture: None,
                    attachments: Vec::new(),
                    total_vram_bytes: 0,
                    host_anon_before_bytes: 0,
                    host_anon_after_bytes: 0,
                    cuda_checkpoint_host_delta_bytes: 0,
                    staged_vma_bytes,
                    cuinterpose_participant,
                    nvidia_fds,
                })
            }
        } else {
            None
        };

        let display_comm = if !comm.is_empty() {
            comm
        } else if let Some(c) = cap {
            c.comm.clone()
        } else {
            format!("pid-{pid}")
        };
        let cmdline = cap
            .map(|c| c.cmdline.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| exe.clone());

        processes.push(ProcessReport {
            pid,
            ppid: entry.ppid,
            pgid: entry.pgid,
            sid: entry.sid,
            comm: display_comm,
            cmdline,
            exe,
            thread_count: entry.threads.len().max(1),
            is_cuda,
            host: HostProcessReport {
                total_dumped_bytes,
                host_dumped_bytes,
                gpu_dumped_bytes,
                shared_dumped_bytes,
                virtual_bytes,
                pages_id,
                vmas,
                fds,
                ghost_files: ghost_files.into_iter().collect(),
            },
            gpu,
        });
    }

    processes.sort_by_key(|p| p.pid);

    // 7. Build GPU topology summary
    let gpus = build_gpu_summaries(
        manifest.as_ref(),
        capture.as_ref(),
        &processes,
        cuinterpose.is_some(),
    );

    // 8. Compute top-level MemorySummary
    let total_disk_bytes = dir_bytes(image_dir);
    let mut summary = MemorySummary {
        total_disk_bytes,
        ghost_file_bytes,
        shm_dir_bytes,
        criu_metadata_bytes,
        host_process_count: processes.len(),
        cuda_process_count: processes.iter().filter(|p| p.is_cuda).count(),
        total_thread_count: processes.iter().map(|p| p.thread_count).sum(),
        ..MemorySummary::default()
    };

    for proc in &processes {
        summary.total_dumped_vma_bytes += proc.host.total_dumped_bytes;
        summary.host_dumped_bytes += proc.host.host_dumped_bytes;
        summary.gpu_dumped_bytes += proc.host.gpu_dumped_bytes;
        summary.shared_dumped_bytes += proc.host.shared_dumped_bytes;
        if let Some(gpu) = &proc.gpu {
            summary.total_pre_checkpoint_vram_bytes += gpu.total_vram_bytes;
        }
        for vma in &proc.host.vmas {
            match vma.category.as_str() {
                "cuda-checkpoint" | "nvidia-device" => summary.gpu_staged_bytes += vma.dumped_bytes,
                "anon" | "glibc-arena" | "allocator-arena" | "jit-code" => {
                    summary.host_anon_bytes += vma.dumped_bytes;
                }
                "heap" | "stack" | "thread-stack" | "kernel" => {
                    summary.host_heap_stack_bytes += vma.dumped_bytes;
                }
                "shared-memory" => summary.shared_memory_bytes += vma.dumped_bytes,
                "dirty-library" | "library-bss" => summary.dirty_library_bytes += vma.dumped_bytes,
                _ => summary.file_backed_bytes += vma.dumped_bytes,
            }
        }
    }
    if summary.gpu_staged_bytes == 0 && summary.gpu_dumped_bytes > 0 {
        summary.gpu_staged_bytes = summary.gpu_dumped_bytes;
    }
    summary.shared_memory_bytes += shm_dir_bytes;

    // 9. Health, logs, and warnings
    let mut health = read_health(image_dir, revision_dir.as_deref());
    if capture.is_none() && summary.cuda_process_count > 0 {
        health.warnings.push(
            "No capture.json present (legacy checkpoint): CUDA processes were inferred from /dev/nvidia* FDs/VMAs and cuinterpose.json.".to_string(),
        );
    }
    if cuinterpose.is_some() {
        health.warnings.push(
            "cuInterpose shared GPU memory is present: restores require matching GPU minor indices and identical cuInterpose library hashes.".to_string(),
        );
    }
    if ghost_file_bytes > 64 * 1024 * 1024 {
        health.warnings.push(format!(
            "Large ghost files preserved in checkpoint ({:.1} MiB): check for open unlinked temporary files.",
            ghost_file_bytes as f64 / (1024.0 * 1024.0)
        ));
    }

    let meta = SnapshotMeta {
        image_id: manifest.as_ref().and_then(|m| m.image.clone()),
        root_pid: manifest.as_ref().and_then(|m| m.root),
        address: manifest.as_ref().and_then(|m| m.address.clone()),
        captured_at_unix_s: capture.as_ref().map(|c| c.captured_at_unix_s),
        has_capture_metadata: capture.is_some(),
        has_cuinterpose: cuinterpose.is_some(),
        cuinterpose_pids: cuinterpose
            .as_ref()
            .map(|c| c.pids.clone())
            .unwrap_or_default(),
        cuinterpose_libraries: cuinterpose
            .as_ref()
            .map(|c| c.libraries.clone())
            .unwrap_or_default(),
        environment: manifest.and_then(|m| m.environment),
    };

    let shared_memory = SharedMemoryReport {
        shm_dir_bytes,
        shm_files,
        cuda_shared_allocations: capture
            .as_ref()
            .map(|c| c.shared_allocations.clone())
            .unwrap_or_default(),
    };

    let timeline = TimelineReport {
        phases: capture.map(|c| c.phases).unwrap_or_default(),
        criu_dump_stats,
        criu_restore_stats,
    };

    Ok(SnapshotReport {
        schema_version: 1,
        source_path: original_input.display().to_string(),
        meta,
        summary,
        gpus,
        processes,
        shared_memory,
        mounts,
        timeline,
        health,
        files,
    })
}

/// On-demand probe of a specific VMA's dumped bytes in `pages-<id>.img`.
pub fn probe_vma(image_dir: &Path, pid: u32, start: u64, end: u64) -> Result<PageProbe> {
    let img_dir = if image_dir.join("img").is_dir() {
        image_dir.join("img")
    } else {
        image_dir.to_path_buf()
    };
    let Some((head, entries)) = criu::read_pagemap(&img_dir.join(format!("pagemap-{pid}.img")))?
    else {
        bail!("no pagemap-{pid}.img found");
    };
    let runs = build_page_runs(&entries);
    let pages_name = format!("pages-{}.img", head.pages_id);
    let pages_path = img_dir.join(&pages_name);
    let mut file =
        File::open(&pages_path).with_context(|| format!("open {}", pages_path.display()))?;

    const MAX_SAMPLE_BYTES: usize = 4 * 1024 * 1024;
    let mut dumped_bytes = 0u64;
    let mut first_file_offset = None;
    let mut sampled = Vec::new();
    let mut zero_pages = 0u64;
    let mut non_zero_pages = 0u64;

    for run in &runs {
        if run.in_parent || run.vaddr_end <= start || run.vaddr_start >= end {
            continue;
        }
        let overlap_start = run.vaddr_start.max(start);
        let overlap_end = run.vaddr_end.min(end);
        let overlap_len = overlap_end.saturating_sub(overlap_start);
        let offset = run.file_offset + (overlap_start - run.vaddr_start);
        if first_file_offset.is_none() {
            first_file_offset = Some(offset);
        }
        dumped_bytes += overlap_len;

        if sampled.len() < MAX_SAMPLE_BYTES {
            let take = (MAX_SAMPLE_BYTES - sampled.len()).min(overlap_len as usize);
            let mut buf = vec![0u8; take];
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut buf)?;
            for page in buf.chunks(PAGE_SIZE as usize) {
                if page.iter().all(|&b| b == 0) {
                    zero_pages += 1;
                } else {
                    non_zero_pages += 1;
                }
            }
            sampled.extend_from_slice(&buf);
        }
    }

    let total_sampled_pages = zero_pages + non_zero_pages;
    let zero_page_ratio = if total_sampled_pages > 0 {
        zero_pages as f64 / total_sampled_pages as f64
    } else {
        0.0
    };
    let shannon_entropy = compute_entropy(&sampled);
    let strings = extract_strings(&sampled, 8, 24);
    let hex_preview = format_hex_preview(&sampled, 256);

    Ok(PageProbe {
        pid,
        start,
        end,
        pages_file: pages_name,
        first_file_offset: first_file_offset.unwrap_or(0),
        dumped_bytes,
        sampled_bytes: sampled.len() as u64,
        zero_pages,
        non_zero_pages,
        zero_page_ratio,
        shannon_entropy,
        strings,
        hex_preview,
    })
}

pub fn diff(left: &SnapshotReport, right: &SnapshotReport) -> DiffReport {
    let left_map: BTreeMap<u32, &ProcessReport> =
        left.processes.iter().map(|p| (p.pid, p)).collect();
    let right_map: BTreeMap<u32, &ProcessReport> =
        right.processes.iter().map(|p| (p.pid, p)).collect();
    let all_pids: BTreeSet<u32> = left_map.keys().chain(right_map.keys()).copied().collect();

    let mut process_diffs = Vec::new();
    for pid in all_pids {
        match (left_map.get(&pid), right_map.get(&pid)) {
            (Some(a), Some(b)) => {
                let host_delta = b.host.host_dumped_bytes as i64 - a.host.host_dumped_bytes as i64;
                let gpu_delta = b.host.gpu_dumped_bytes as i64 - a.host.gpu_dumped_bytes as i64;
                let total_delta =
                    b.host.total_dumped_bytes as i64 - a.host.total_dumped_bytes as i64;
                process_diffs.push(ProcessDiff {
                    pid,
                    comm: b.comm.clone(),
                    is_cuda: a.is_cuda || b.is_cuda,
                    status: if total_delta == 0 {
                        "unchanged".to_string()
                    } else {
                        "changed".to_string()
                    },
                    host_delta,
                    gpu_delta,
                    total_delta,
                });
            }
            (None, Some(b)) => {
                process_diffs.push(ProcessDiff {
                    pid,
                    comm: b.comm.clone(),
                    is_cuda: b.is_cuda,
                    status: "added".to_string(),
                    host_delta: b.host.host_dumped_bytes as i64,
                    gpu_delta: b.host.gpu_dumped_bytes as i64,
                    total_delta: b.host.total_dumped_bytes as i64,
                });
            }
            (Some(a), None) => {
                process_diffs.push(ProcessDiff {
                    pid,
                    comm: a.comm.clone(),
                    is_cuda: a.is_cuda,
                    status: "removed".to_string(),
                    host_delta: -(a.host.host_dumped_bytes as i64),
                    gpu_delta: -(a.host.gpu_dumped_bytes as i64),
                    total_delta: -(a.host.total_dumped_bytes as i64),
                });
            }
            (None, None) => {}
        }
    }
    process_diffs.sort_by_key(|a| std::cmp::Reverse(a.total_delta.abs()));

    DiffReport {
        left_path: left.source_path.clone(),
        right_path: right.source_path.clone(),
        total_disk_delta: right.summary.total_disk_bytes as i64
            - left.summary.total_disk_bytes as i64,
        host_dumped_delta: right.summary.host_dumped_bytes as i64
            - left.summary.host_dumped_bytes as i64,
        gpu_dumped_delta: right.summary.gpu_dumped_bytes as i64
            - left.summary.gpu_dumped_bytes as i64,
        shared_dumped_delta: right.summary.shared_dumped_bytes as i64
            - left.summary.shared_dumped_bytes as i64,
        vram_delta: right.summary.total_pre_checkpoint_vram_bytes as i64
            - left.summary.total_pre_checkpoint_vram_bytes as i64,
        process_diffs,
    }
}

/// Generate a realistic synthetic 4-GPU vLLM TP=4 checkpoint report for
/// exploring the browser UI without a live GPU node.
pub fn demo_report() -> SnapshotReport {
    let gpus = vec![
        GpuSummary {
            minor: 0,
            uuid: "GPU-4a1f9c20-8b3d-4e7a-a910-000000000000".into(),
            name: "NVIDIA H200 SXM 141GB".into(),
            total_vram_bytes: 141 * (1 << 30),
            used_vram_bytes: 1_820 * (1 << 20),
            pci_bus_id: "00000000:1b:00.0".into(),
            cuinterpose_locked: true,
            attached_processes: vec![GpuAttachedProcess {
                pid: 142,
                comm: "VLLM::Worker_TP0".into(),
                vram_bytes: 1_820 * (1 << 20),
                cuda_checkpoint_host_delta_bytes: 1_490 * (1 << 20),
            }],
        },
        GpuSummary {
            minor: 1,
            uuid: "GPU-4a1f9c20-8b3d-4e7a-a910-000000000001".into(),
            name: "NVIDIA H200 SXM 141GB".into(),
            total_vram_bytes: 141 * (1 << 30),
            used_vram_bytes: 1_790 * (1 << 20),
            pci_bus_id: "00000000:43:00.0".into(),
            cuinterpose_locked: true,
            attached_processes: vec![GpuAttachedProcess {
                pid: 143,
                comm: "VLLM::Worker_TP1".into(),
                vram_bytes: 1_790 * (1 << 20),
                cuda_checkpoint_host_delta_bytes: 1_470 * (1 << 20),
            }],
        },
        GpuSummary {
            minor: 2,
            uuid: "GPU-4a1f9c20-8b3d-4e7a-a910-000000000002".into(),
            name: "NVIDIA H200 SXM 141GB".into(),
            total_vram_bytes: 141 * (1 << 30),
            used_vram_bytes: 1_810 * (1 << 20),
            pci_bus_id: "00000000:52:00.0".into(),
            cuinterpose_locked: true,
            attached_processes: vec![GpuAttachedProcess {
                pid: 144,
                comm: "VLLM::Worker_TP2".into(),
                vram_bytes: 1_810 * (1 << 20),
                cuda_checkpoint_host_delta_bytes: 1_480 * (1 << 20),
            }],
        },
        GpuSummary {
            minor: 3,
            uuid: "GPU-4a1f9c20-8b3d-4e7a-a910-000000000003".into(),
            name: "NVIDIA H200 SXM 141GB".into(),
            total_vram_bytes: 141 * (1 << 30),
            used_vram_bytes: 1_805 * (1 << 20),
            pci_bus_id: "00000000:61:00.0".into(),
            cuinterpose_locked: true,
            attached_processes: vec![GpuAttachedProcess {
                pid: 145,
                comm: "VLLM::Worker_TP3".into(),
                vram_bytes: 1_805 * (1 << 20),
                cuda_checkpoint_host_delta_bytes: 1_475 * (1 << 20),
            }],
        },
    ];

    let api_server = ProcessReport {
        pid: 42,
        ppid: 1,
        pgid: 42,
        sid: 42,
        comm: "vllm-api-server".into(),
        cmdline: "python3 -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-32B --tensor-parallel-size 4".into(),
        exe: "/usr/bin/python3.12".into(),
        thread_count: 14,
        is_cuda: false,
        host: HostProcessReport {
            total_dumped_bytes: 412 * (1 << 20),
            host_dumped_bytes: 396 * (1 << 20),
            gpu_dumped_bytes: 0,
            shared_dumped_bytes: 16 * (1 << 20),
            virtual_bytes: 2_800 * (1 << 20),
            pages_id: Some(1),
            vmas: vec![
                VmaReport {
                    start: 0x7f10_0000_0000,
                    end: 0x7f10_1400_0000,
                    virtual_bytes: 320 * (1 << 20),
                    dumped_bytes: 292 * (1 << 20),
                    domain: "host".into(),
                    category: "anon".into(),
                    perms: "rw-p".into(),
                    path: "[anon]".into(),
                    pages_id: Some(1),
                    pages_offset: Some(0),
                    in_parent: false,
                },
                VmaReport {
                    start: 0x55a0_1000_0000,
                    end: 0x55a0_1600_0000,
                    virtual_bytes: 96 * (1 << 20),
                    dumped_bytes: 78 * (1 << 20),
                    domain: "host".into(),
                    category: "heap".into(),
                    perms: "rw-p".into(),
                    path: "[heap]".into(),
                    pages_id: Some(1),
                    pages_offset: Some(292 * (1 << 20)),
                    in_parent: false,
                },
                VmaReport {
                    start: 0x7f11_2000_0000,
                    end: 0x7f11_2300_0000,
                    virtual_bytes: 48 * (1 << 20),
                    dumped_bytes: 26 * (1 << 20),
                    domain: "host".into(),
                    category: "dirty-library".into(),
                    perms: "rw-p".into(),
                    path: "/usr/local/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so".into(),
                    pages_id: Some(1),
                    pages_offset: Some(370 * (1 << 20)),
                    in_parent: false,
                },
                VmaReport {
                    start: 0x7f12_0000_0000,
                    end: 0x7f12_0100_0000,
                    virtual_bytes: 16 * (1 << 20),
                    dumped_bytes: 16 * (1 << 20),
                    domain: "shared".into(),
                    category: "shared-memory".into(),
                    perms: "rw-s".into(),
                    path: "/dev/shm/vllm-zmq-ring".into(),
                    pages_id: Some(1),
                    pages_offset: Some(396 * (1 << 20)),
                    in_parent: false,
                },
            ],
            fds: vec![
                FdReport { fd: 3, kind: "inet-socket".into(), target: "tcp :8000 (LISTEN)".into(), is_nvidia: false },
                FdReport { fd: 7, kind: "unix-socket".into(), target: "/tmp/vllm-engine-core.sock".into(), is_nvidia: false },
                FdReport { fd: 11, kind: "file".into(), target: "/dev/shm/vllm-zmq-ring".into(), is_nvidia: false },
            ],
            ghost_files: Vec::new(),
        },
        gpu: None,
    };

    let engine_core = ProcessReport {
        pid: 88,
        ppid: 42,
        pgid: 42,
        sid: 42,
        comm: "VLLM::EngineCore".into(),
        cmdline: "VLLM::EngineCore --tp 4".into(),
        exe: "/usr/bin/python3.12".into(),
        thread_count: 8,
        is_cuda: false,
        host: HostProcessReport {
            total_dumped_bytes: 284 * (1 << 20),
            host_dumped_bytes: 268 * (1 << 20),
            gpu_dumped_bytes: 0,
            shared_dumped_bytes: 16 * (1 << 20),
            virtual_bytes: 1_900 * (1 << 20),
            pages_id: Some(2),
            vmas: vec![
                VmaReport {
                    start: 0x7f20_0000_0000,
                    end: 0x7f20_1200_0000,
                    virtual_bytes: 288 * (1 << 20),
                    dumped_bytes: 230 * (1 << 20),
                    domain: "host".into(),
                    category: "anon".into(),
                    perms: "rw-p".into(),
                    path: "[anon]".into(),
                    pages_id: Some(2),
                    pages_offset: Some(0),
                    in_parent: false,
                },
                VmaReport {
                    start: 0x55b0_0000_0000,
                    end: 0x55b0_0300_0000,
                    virtual_bytes: 48 * (1 << 20),
                    dumped_bytes: 38 * (1 << 20),
                    domain: "host".into(),
                    category: "heap".into(),
                    perms: "rw-p".into(),
                    path: "[heap]".into(),
                    pages_id: Some(2),
                    pages_offset: Some(230 * (1 << 20)),
                    in_parent: false,
                },
                VmaReport {
                    start: 0x7f22_0000_0000,
                    end: 0x7f22_0100_0000,
                    virtual_bytes: 16 * (1 << 20),
                    dumped_bytes: 16 * (1 << 20),
                    domain: "shared".into(),
                    category: "shared-memory".into(),
                    perms: "rw-s".into(),
                    path: "/dev/shm/vllm-zmq-ring".into(),
                    pages_id: Some(2),
                    pages_offset: Some(268 * (1 << 20)),
                    in_parent: false,
                },
            ],
            fds: vec![
                FdReport {
                    fd: 4,
                    kind: "unix-socket".into(),
                    target: "/tmp/vllm-engine-core.sock".into(),
                    is_nvidia: false,
                },
                FdReport {
                    fd: 9,
                    kind: "pipe".into(),
                    target: "pipe:[worker-broadcast]".into(),
                    is_nvidia: false,
                },
            ],
            ghost_files: Vec::new(),
        },
        gpu: None,
    };

    let mut processes = vec![api_server, engine_core];
    for (rank, gpu) in gpus.iter().enumerate() {
        let pid = 142 + rank as u32;
        let vram = gpu.used_vram_bytes;
        let gpu_staged = gpu.attached_processes[0].cuda_checkpoint_host_delta_bytes;
        let host_anon = (620 + rank as u64 * 12) * (1 << 20);
        let dirty_so = 145 * (1 << 20);
        let shm_vma = 64 * (1 << 20);
        let total = gpu_staged + host_anon + dirty_so + shm_vma;
        let pages_id = 3 + rank as u32;

        processes.push(ProcessReport {
            pid,
            ppid: 88,
            pgid: 42,
            sid: 42,
            comm: format!("VLLM::Worker_TP{rank}"),
            cmdline: format!("VLLM::Worker_TP{rank} (cuda:{rank}, cuInterpose preloaded)"),
            exe: "/usr/bin/python3.12".into(),
            thread_count: 26,
            is_cuda: true,
            host: HostProcessReport {
                total_dumped_bytes: total,
                host_dumped_bytes: host_anon + dirty_so,
                gpu_dumped_bytes: gpu_staged,
                shared_dumped_bytes: shm_vma,
                virtual_bytes: 64 * (1 << 30),
                pages_id: Some(pages_id),
                vmas: vec![
                    VmaReport {
                        start: 0x7f40_0000_0000,
                        end: 0x7f40_0000_0000 + gpu_staged + (64 << 20),
                        virtual_bytes: gpu_staged + (64 << 20),
                        dumped_bytes: gpu_staged,
                        domain: "gpu".into(),
                        category: "cuda-checkpoint".into(),
                        perms: "rw-p".into(),
                        path: format!("[cuda-checkpoint staged GPU {rank} state]"),
                        pages_id: Some(pages_id),
                        pages_offset: Some(0),
                        in_parent: false,
                    },
                    VmaReport {
                        start: 0x7f50_0000_0000,
                        end: 0x7f50_0000_0000 + host_anon + (32 << 20),
                        virtual_bytes: host_anon + (32 << 20),
                        dumped_bytes: host_anon,
                        domain: "host".into(),
                        category: "anon".into(),
                        perms: "rw-p".into(),
                        path: "[anon] (Python + PyTorch + CUDA graph capture metadata)".into(),
                        pages_id: Some(pages_id),
                        pages_offset: Some(gpu_staged),
                        in_parent: false,
                    },
                    VmaReport {
                        start: 0x7f60_0000_0000,
                        end: 0x7f60_1400_0000,
                        virtual_bytes: 320 * (1 << 20),
                        dumped_bytes: dirty_so,
                        domain: "host".into(),
                        category: "dirty-library".into(),
                        perms: "rw-p".into(),
                        path: "/usr/local/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so"
                            .into(),
                        pages_id: Some(pages_id),
                        pages_offset: Some(gpu_staged + host_anon),
                        in_parent: false,
                    },
                    VmaReport {
                        start: 0x7f70_0000_0000,
                        end: 0x7f70_0400_0000,
                        virtual_bytes: shm_vma,
                        dumped_bytes: shm_vma,
                        domain: "shared".into(),
                        category: "shared-memory".into(),
                        perms: "rw-s".into(),
                        path: format!("/dev/shm/nccl-shm-tp{rank}"),
                        pages_id: Some(pages_id),
                        pages_offset: Some(gpu_staged + host_anon + dirty_so),
                        in_parent: false,
                    },
                ],
                fds: vec![
                    FdReport {
                        fd: 12,
                        kind: "file".into(),
                        target: "/dev/nvidiactl".into(),
                        is_nvidia: true,
                    },
                    FdReport {
                        fd: 13,
                        kind: "file".into(),
                        target: "/dev/nvidia-uvm".into(),
                        is_nvidia: true,
                    },
                    FdReport {
                        fd: 14,
                        kind: "file".into(),
                        target: format!("/dev/nvidia{rank}"),
                        is_nvidia: true,
                    },
                    FdReport {
                        fd: 19,
                        kind: "unix-socket".into(),
                        target: format!("/tmp/cuinterpose-{pid}.sock"),
                        is_nvidia: false,
                    },
                ],
                ghost_files: Vec::new(),
            },
            gpu: Some(GpuProcessReport {
                attribution_source: "capture".into(),
                host_pid_at_capture: Some(81000 + rank as i32),
                attachments: vec![GpuProcessAttachment {
                    gpu_minor: gpu.minor,
                    gpu_uuid: gpu.uuid.clone(),
                    vram_bytes: vram,
                }],
                total_vram_bytes: vram,
                host_anon_before_bytes: host_anon,
                host_anon_after_bytes: host_anon + gpu_staged,
                cuda_checkpoint_host_delta_bytes: gpu_staged,
                staged_vma_bytes: gpu_staged,
                cuinterpose_participant: true,
                nvidia_fds: vec![
                    "fd 12: /dev/nvidiactl".into(),
                    "fd 13: /dev/nvidia-uvm".into(),
                    format!("fd 14: /dev/nvidia{rank}"),
                ],
            }),
        });
    }

    let total_dumped: u64 = processes.iter().map(|p| p.host.total_dumped_bytes).sum();
    let host_dumped: u64 = processes.iter().map(|p| p.host.host_dumped_bytes).sum();
    let gpu_dumped: u64 = processes.iter().map(|p| p.host.gpu_dumped_bytes).sum();
    let shared_dumped: u64 = processes.iter().map(|p| p.host.shared_dumped_bytes).sum();
    let total_vram: u64 = gpus.iter().map(|g| g.used_vram_bytes).sum();
    let shm_dir_bytes = 96 * (1 << 20);
    let criu_metadata_bytes = 14 * (1 << 20);

    SnapshotReport {
        schema_version: 1,
        source_path: "demo://default/qwen3-32b-tp4/a91f4c2e/image".into(),
        meta: SnapshotMeta {
            image_id: Some("9f8b7c6d-1234-4a5b-9c8d-0123456789ab".into()),
            root_pid: Some(42),
            address: Some("10.244.3.18".into()),
            captured_at_unix_s: Some(1_764_614_000),
            has_capture_metadata: true,
            has_cuinterpose: true,
            cuinterpose_pids: vec![142, 143, 144, 145],
            cuinterpose_libraries: BTreeMap::from([
                ("libcuinterpose.so".into(), "7e2a1f9c88b4d0e3c1a2b3d4e5f60718293a4b5c6d7e8f90123456789abcdef0".into()),
                ("libcuinterpose_core.so".into(), "19b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c3d2e1f0a9b8".into()),
            ]),
            environment: Some(serde_json::json!({
                "kernel": "6.8.0-49-generic",
                "driver": "580.65.06",
                "cuda": "13.0",
                "arch": "x86_64",
                "gpu_product": "NVIDIA H200 SXM 141GB"
            })),
        },
        summary: MemorySummary {
            total_disk_bytes: total_dumped + shm_dir_bytes + criu_metadata_bytes,
            total_dumped_vma_bytes: total_dumped,
            host_dumped_bytes: host_dumped,
            gpu_dumped_bytes: gpu_dumped,
            shared_dumped_bytes: shared_dumped,
            total_pre_checkpoint_vram_bytes: total_vram,
            host_anon_bytes: host_dumped - (116 * (1 << 20)) - (606 * (1 << 20)),
            host_heap_stack_bytes: 116 * (1 << 20),
            gpu_staged_bytes: gpu_dumped,
            shared_memory_bytes: shared_dumped + shm_dir_bytes,
            dirty_library_bytes: 606 * (1 << 20),
            file_backed_bytes: 0,
            ghost_file_bytes: 0,
            shm_dir_bytes,
            criu_metadata_bytes,
            host_process_count: processes.len(),
            cuda_process_count: 4,
            total_thread_count: processes.iter().map(|p| p.thread_count).sum(),
        },
        gpus,
        processes,
        shared_memory: SharedMemoryReport {
            shm_dir_bytes,
            shm_files: vec![
                ShmFileEntry { path: "vllm-zmq-ring".into(), bytes: 16 * (1 << 20) },
                ShmFileEntry { path: "nccl-shm-tp0".into(), bytes: 20 * (1 << 20) },
                ShmFileEntry { path: "nccl-shm-tp1".into(), bytes: 20 * (1 << 20) },
                ShmFileEntry { path: "nccl-shm-tp2".into(), bytes: 20 * (1 << 20) },
                ShmFileEntry { path: "nccl-shm-tp3".into(), bytes: 20 * (1 << 20) },
            ],
            cuda_shared_allocations: vec![
                CudaSharedAllocation {
                    kind: "VMM".into(),
                    size_bytes: 256 * (1 << 20),
                    pids: vec![142, 143, 144, 145],
                    description: "vLLM custom all-reduce symmetric NVLink buffer".into(),
                },
                CudaSharedAllocation {
                    kind: "IPC".into(),
                    size_bytes: 64 * (1 << 20),
                    pids: vec![142, 143],
                    description: "TP0<->TP1 peer staging handle".into(),
                },
                CudaSharedAllocation {
                    kind: "IPC".into(),
                    size_bytes: 64 * (1 << 20),
                    pids: vec![144, 145],
                    description: "TP2<->TP3 peer staging handle".into(),
                },
            ],
        },
        mounts: vec![
            MountReport { mnt_id: 1, parent_mnt_id: 0, mountpoint: "/".into(), source: "overlay".into(), root: "/".into(), options: "rw,relatime".into() },
            MountReport { mnt_id: 2, parent_mnt_id: 1, mountpoint: "/dev/shm".into(), source: "shm".into(), root: "/".into(), options: "rw,nosuid,nodev,size=16g".into() },
            MountReport { mnt_id: 3, parent_mnt_id: 1, mountpoint: "/run/snapshotd/tools".into(), source: "/var/lib/snapshotd/tools".into(), root: "/".into(), options: "ro,bind".into() },
        ],
        timeline: TimelineReport {
            phases: vec![
                CapturePhase { name: "VllmPrepare".into(), start_ms: 0.0, duration_ms: 1420.0 },
                CapturePhase { name: "CuinterposePrepare".into(), start_ms: 1420.0, duration_ms: 185.0 },
                CapturePhase { name: "CudaCheckpoint".into(), start_ms: 1605.0, duration_ms: 1890.0 },
                CapturePhase { name: "CriuDump".into(), start_ms: 3495.0, duration_ms: 3120.0 },
                CapturePhase { name: "CopySharedMemoryOut".into(), start_ms: 6615.0, duration_ms: 210.0 },
            ],
            criu_dump_stats: Some(CriuDumpStats {
                freezing_time_us: 48_200,
                frozen_time_us: 3_010_000,
                memdump_time_us: 2_640_000,
                memwrite_time_us: 2_190_000,
                pages_scanned: 2_650_000,
                pages_skipped_parent: 0,
                pages_written: 2_480_000,
                pages_lazy: 0,
            }),
            criu_restore_stats: None,
        },
        health: HealthReport {
            restores: vec![
                "9f8b7c6d-1234-4a5b-9c8d-0123456789ab pod/qwen3-32b-7f9b ok 8.0s".into(),
                "9f8b7c6d-1234-4a5b-9c8d-0123456789ab pod/qwen3-32b-4c2a ok 7.8s".into(),
            ],
            condemned: Vec::new(),
            dump_log_tail: "(00.048200) Frozen 6 processes (126 threads)\n(03.118400) Dumping finished successfully\n".into(),
            server_log_tail: "INFO: /checkpoint/prepare released model weights and KV cache in 1.42s\n".into(),
            warnings: vec![
                "cuInterpose shared GPU memory is present: restores require matching GPU minor indices and identical cuInterpose library hashes.".into(),
            ],
        },
        files: vec![
            ImageFileEntry { name: "pages-3.img".into(), bytes: 2_319 * (1 << 20), kind: "pages".into() },
            ImageFileEntry { name: "pages-4.img".into(), bytes: 2_311 * (1 << 20), kind: "pages".into() },
            ImageFileEntry { name: "pages-5.img".into(), bytes: 2_333 * (1 << 20), kind: "pages".into() },
            ImageFileEntry { name: "pages-6.img".into(), bytes: 2_340 * (1 << 20), kind: "pages".into() },
            ImageFileEntry { name: "pages-1.img".into(), bytes: 412 * (1 << 20), kind: "pages".into() },
            ImageFileEntry { name: "pages-2.img".into(), bytes: 284 * (1 << 20), kind: "pages".into() },
            ImageFileEntry { name: "cuinterpose.state".into(), bytes: 4 * (1 << 20), kind: "cuinterpose".into() },
            ImageFileEntry { name: "files.img".into(), bytes: 2 * (1 << 20), kind: "metadata".into() },
        ],
    }
}

// --- Internal helpers ---

struct FileTableEntry {
    kind: &'static str,
    target: String,
}

struct PageRun {
    vaddr_start: u64,
    vaddr_end: u64,
    file_offset: u64,
    in_parent: bool,
}

fn read_json_optional<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Option<T>> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .with_context(|| format!("parse {}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

fn classify_img_file(name: &str) -> &'static str {
    if name.starts_with("pages-") && name.ends_with(".img") {
        "pages"
    } else if name.starts_with("ghost-file-") {
        "ghost"
    } else if name.starts_with("cuinterpose") {
        "cuinterpose"
    } else if name.ends_with(".log") {
        "log"
    } else {
        "metadata"
    }
}

fn collect_tree_files(root: &Path, dir: &Path, out: &mut Vec<ShmFileEntry>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        let meta = entry.metadata()?;
        if meta.is_dir() {
            collect_tree_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            out.push(ShmFileEntry {
                path: rel,
                bytes: meta.len(),
            });
        }
    }
    Ok(())
}

fn parse_file_table(img_dir: &Path) -> Result<BTreeMap<u32, FileTableEntry>> {
    let mut table = BTreeMap::new();
    for entry in criu::read_messages::<RegFileEntry>(&img_dir.join("reg-files.img"))? {
        table.insert(
            entry.id,
            FileTableEntry {
                kind: "file",
                target: entry.name,
            },
        );
    }
    for entry in criu::read_messages::<FileEntry>(&img_dir.join("files.img"))? {
        let kind = fd_types::name(entry.r#type);
        let target = if let Some(reg) = entry.reg {
            reg.name
        } else if let Some(usk) = entry.usk {
            usk.name
                .as_deref()
                .map(|b| String::from_utf8_lossy(b).trim_matches('\0').to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("unix:ino={}", usk.ino))
        } else if let Some(isk) = entry.isk {
            format!("inet :{} -> :{}", isk.src_port, isk.dst_port)
        } else if let Some(memfd) = entry.memfd {
            format!(
                "memfd:{}",
                memfd.name.unwrap_or_else(|| memfd.inode_id.to_string())
            )
        } else {
            format!("{kind}#{}", entry.id)
        };
        table.insert(entry.id, FileTableEntry { kind, target });
    }
    Ok(table)
}

fn parse_mounts(img_dir: &Path) -> Result<Vec<MountReport>> {
    let mut mounts = Vec::new();
    if !img_dir.is_dir() {
        return Ok(mounts);
    }
    for entry in fs::read_dir(img_dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("mountpoints-") && name.ends_with(".img") {
            for mnt in criu::read_messages::<MntEntry>(&entry.path())? {
                mounts.push(MountReport {
                    mnt_id: mnt.mnt_id.unwrap_or(0),
                    parent_mnt_id: mnt.parent_mnt_id,
                    mountpoint: mnt.mountpoint,
                    source: mnt.source,
                    root: mnt.root,
                    options: mnt.options,
                });
            }
        }
    }
    mounts.sort_by_key(|m| m.mnt_id);
    Ok(mounts)
}

fn parse_stats_dump(img_dir: &Path) -> Result<Option<CriuDumpStats>> {
    let stats: Vec<StatsEntry> = criu::read_messages(&img_dir.join("stats-dump"))?;
    Ok(stats.into_iter().find_map(|s| {
        s.dump.map(|d: DumpStatsEntry| CriuDumpStats {
            freezing_time_us: d.freezing_time,
            frozen_time_us: d.frozen_time,
            memdump_time_us: d.memdump_time,
            memwrite_time_us: d.memwrite_time,
            pages_scanned: d.pages_scanned,
            pages_skipped_parent: d.pages_skipped_parent,
            pages_written: d.pages_written,
            pages_lazy: d.pages_lazy,
        })
    }))
}

fn parse_stats_restore(img_dir: &Path) -> Result<Option<CriuRestoreStats>> {
    let stats: Vec<StatsEntry> = criu::read_messages(&img_dir.join("stats-restore"))?;
    Ok(stats.into_iter().find_map(|s| {
        s.restore.map(|r: RestoreStatsEntry| CriuRestoreStats {
            pages_compared: r.pages_compared,
            pages_skipped_cow: r.pages_skipped_cow,
            forking_time_us: r.forking_time,
            restore_time_us: r.restore_time,
            pages_restored: r.pages_restored.unwrap_or(0),
        })
    }))
}

fn read_comm(img_dir: &Path, pid: u32) -> String {
    criu::read_messages::<CoreEntry>(&img_dir.join(format!("core-{pid}.img")))
        .ok()
        .and_then(|mut entries| entries.drain(..).find_map(|c| c.tc.map(|tc| tc.comm)))
        .unwrap_or_default()
}

fn read_process_fds(
    img_dir: &Path,
    pid: u32,
    file_table: &BTreeMap<u32, FileTableEntry>,
) -> Result<Vec<FdReport>> {
    // In CRIU, `ids-<pid>.img` gives `files_id`, which names `fdinfo-<files_id>.img`.
    // Fall back to `fdinfo-<pid>.img` when `ids-<pid>.img` is absent.
    let files_id = criu::read_messages::<TaskKobjIdsEntry>(&img_dir.join(format!("ids-{pid}.img")))
        .ok()
        .and_then(|entries| entries.into_iter().next())
        .map(|ids| ids.files_id)
        .unwrap_or(pid);
    let entries: Vec<FdinfoEntry> =
        criu::read_messages(&img_dir.join(format!("fdinfo-{files_id}.img")))?;
    let mut fds: Vec<FdReport> = entries
        .into_iter()
        .map(|entry| {
            let (kind, target) = match file_table.get(&entry.id) {
                Some(found) => (found.kind.to_string(), found.target.clone()),
                None => (
                    fd_types::name(entry.r#type).to_string(),
                    format!("id={}", entry.id),
                ),
            };
            let is_nvidia = target.contains("/dev/nvidia");
            FdReport {
                fd: entry.fd,
                kind,
                target,
                is_nvidia,
            }
        })
        .collect();
    fds.sort_by_key(|f| f.fd);
    Ok(fds)
}

fn build_page_runs(entries: &[criu::PagemapEntry]) -> Vec<PageRun> {
    let mut runs = Vec::with_capacity(entries.len());
    let mut file_offset = 0u64;
    for entry in entries {
        let len = entry.page_count().saturating_mul(PAGE_SIZE);
        let in_parent = entry.in_parent.unwrap_or(false);
        runs.push(PageRun {
            vaddr_start: entry.vaddr,
            vaddr_end: entry.vaddr.saturating_add(len),
            file_offset,
            in_parent,
        });
        if !in_parent {
            file_offset = file_offset.saturating_add(len);
        }
    }
    runs
}

fn vma_dumped_bytes(runs: &[PageRun], start: u64, end: u64) -> (u64, Option<u64>, bool) {
    let mut dumped = 0u64;
    let mut first_offset = None;
    let mut any_in_parent = false;
    for run in runs {
        if run.vaddr_end <= start || run.vaddr_start >= end {
            continue;
        }
        let overlap_start = run.vaddr_start.max(start);
        let overlap_end = run.vaddr_end.min(end);
        let len = overlap_end.saturating_sub(overlap_start);
        if run.in_parent {
            any_in_parent = true;
        } else {
            if first_offset.is_none() {
                first_offset = Some(run.file_offset + (overlap_start - run.vaddr_start));
            }
            dumped = dumped.saturating_add(len);
        }
    }
    (dumped, first_offset, any_in_parent)
}

fn resolve_vma_path(vma: &criu::VmaEntry, file_table: &BTreeMap<u32, FileTableEntry>) -> String {
    if vma.status & vma_status::AREA_HEAP != 0 {
        return "[heap]".to_string();
    }
    if vma.status & vma_status::AREA_STACK != 0 {
        return "[stack]".to_string();
    }
    if vma.status & vma_status::AREA_VDSO != 0 {
        return "[vdso]".to_string();
    }
    if vma.status & vma_status::AREA_VVAR != 0 {
        return "[vvar]".to_string();
    }
    if vma.status & vma_status::AREA_VSYSCALL != 0 {
        return "[vsyscall]".to_string();
    }
    if vma.status & (vma_status::FILE_PRIVATE | vma_status::FILE_SHARED) != 0 {
        let lookup = if vma.shmid != 0 { vma.shmid } else { vma.fd };
        if let Ok(id) = u32::try_from(lookup)
            && let Some(entry) = file_table.get(&id)
        {
            return entry.target.clone();
        }
    }
    if vma.status & vma_status::AREA_MEMFD != 0 {
        return format!("/memfd:shmid={}", vma.shmid);
    }
    if vma.status & vma_status::AREA_SYSVIPC != 0 {
        return format!("/SYSV{:08x}", vma.shmid);
    }
    if vma.status & vma_status::ANON_SHARED != 0 {
        return format!("[anon-shared:{}]", vma.shmid);
    }
    "[anon]".to_string()
}

fn parse_shmem_pagemaps(img_dir: &Path) -> Result<BTreeMap<u64, u64>> {
    let mut out = BTreeMap::new();
    if !img_dir.is_dir() {
        return Ok(out);
    }
    for entry in fs::read_dir(img_dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(rest) = name.strip_prefix("pagemap-shmem-")
            && let Some(id_str) = rest.strip_suffix(".img")
            && let Ok(shmid) = id_str.parse::<u64>()
            && let Some((_, entries)) = criu::read_pagemap(&entry.path())?
        {
            let bytes: u64 = entries
                .iter()
                .filter(|e| !e.in_parent.unwrap_or(false))
                .map(|e| e.page_count().saturating_mul(PAGE_SIZE))
                .sum();
            out.insert(shmid, bytes);
        }
    }
    Ok(out)
}

fn classify_vma_refined(
    vma: &criu::VmaEntry,
    path: &str,
    start_stack: u64,
    dumped_bytes: u64,
    is_cuda_staged: bool,
    prev: Option<(&criu::VmaEntry, &str)>,
    next: Option<(&criu::VmaEntry, &str)>,
) -> (&'static str, &'static str, Option<String>) {
    let (domain, cat) = classify_vma(vma.status, path, is_cuda_staged);
    if cat != "anon" {
        return (domain, cat, None);
    }

    let vlen = vma.end.saturating_sub(vma.start);

    // 1. Main thread stack identified by mm_entry.start_stack
    if start_stack >= vma.start && start_stack < vma.end {
        return ("host", "stack", Some("[stack]".to_string()));
    }

    // 2. Executable anonymous mapping -> JIT code (Triton, regex, libffi, etc.)
    if vma.prot & 0x4 != 0 {
        return ("host", "jit-code", Some("[jit-code]".to_string()));
    }

    // 3. ELF .bss section of a shared library: rw-p anonymous VMA immediately
    //    following a .so rw-p data segment (and either bounded by the same .so
    //    or <= 2 MiB, or sandwiched between segments of the same .so).
    if let Some((pv, ppath)) = prev
        && pv.end == vma.start
        && ppath.contains(".so")
        && pv.prot & 0x2 != 0
    {
        let next_same_so = next.is_some_and(|(_, npath)| npath == ppath);
        if next_same_so || vlen <= 2 * 1024 * 1024 {
            let base = ppath.rsplit('/').next().unwrap_or(ppath);
            return ("host", "library-bss", Some(format!("{base} [.bss]")));
        }
    }

    // 4. glibc malloc 64 MiB thread arena: starts on a 64 MiB boundary and is
    //    immediately followed by a PROT_NONE guard filling the rest of the 64 MiB slot.
    const ARENA_ALIGN: u64 = 64 * 1024 * 1024;
    if vma.start.is_multiple_of(ARENA_ALIGN)
        && let Some((nv, _)) = next
        && vma.end == nv.start
        && nv.prot == 0
        && nv.end.is_multiple_of(ARENA_ALIGN)
    {
        return (
            "host",
            "glibc-arena",
            Some("[glibc malloc arena]".to_string()),
        );
    }

    // 5. Thread stack: preceded by a small PROT_NONE guard page (4–64 KiB)
    //    and sized like a pthread stack (64 KiB – 16 MiB).
    if (64 * 1024..=16 * 1024 * 1024).contains(&vlen)
        && let Some((pv, _)) = prev
        && pv.end == vma.start
        && pv.prot == 0
        && pv.end.saturating_sub(pv.start) <= 64 * 1024
    {
        return ("host", "thread-stack", Some("[thread stack]".to_string()));
    }

    // 6. Sparse large virtual reservation (>= 512 MiB, < 50% resident):
    //    allocator arena (jemalloc / mimalloc / PyTorch / runtime heap).
    if vlen >= 512 * 1024 * 1024 && dumped_bytes < vlen / 2 {
        return (
            "host",
            "allocator-arena",
            Some("[allocator arena reservation]".to_string()),
        );
    }

    (domain, cat, None)
}

fn classify_vma(status: u32, path: &str, is_cuda_staged: bool) -> (&'static str, &'static str) {
    if is_cuda_staged {
        return ("gpu", "cuda-checkpoint");
    }
    if path.starts_with("/dev/nvidia") {
        return ("gpu", "nvidia-device");
    }
    if status & (vma_status::AREA_MEMFD | vma_status::AREA_SYSVIPC | vma_status::ANON_SHARED) != 0
        || path.starts_with("/dev/shm/")
        || path.starts_with("/memfd:")
        || path.starts_with("/SYSV")
    {
        return ("shared", "shared-memory");
    }
    if status & vma_status::AREA_HEAP != 0 {
        return ("host", "heap");
    }
    if status & vma_status::AREA_STACK != 0 {
        return ("host", "stack");
    }
    if status & (vma_status::AREA_VDSO | vma_status::AREA_VVAR | vma_status::AREA_VSYSCALL) != 0 {
        return ("host", "kernel");
    }
    if path.contains(".so") {
        return ("host", "dirty-library");
    }
    if path == "[anon]" || path.is_empty() || (status & vma_status::ANON_PRIVATE != 0) {
        return ("host", "anon");
    }
    ("host", "file")
}

fn format_perms(prot: u32, flags: u32) -> String {
    let r = if prot & 0x1 != 0 { 'r' } else { '-' };
    let w = if prot & 0x2 != 0 { 'w' } else { '-' };
    let x = if prot & 0x4 != 0 { 'x' } else { '-' };
    let s = if flags & 0x01 != 0 { 's' } else { 'p' };
    format!("{r}{w}{x}{s}")
}

fn build_gpu_summaries(
    manifest: Option<&RawManifest>,
    capture: Option<&CaptureMetadata>,
    processes: &[ProcessReport],
    cuinterpose_locked: bool,
) -> Vec<GpuSummary> {
    let mut by_minor: BTreeMap<u32, GpuSummary> = BTreeMap::new();
    if let Some(m) = manifest {
        for g in &m.gpus {
            by_minor.insert(
                g.minor,
                GpuSummary {
                    minor: g.minor,
                    uuid: g.uuid.clone(),
                    cuinterpose_locked,
                    ..GpuSummary::default()
                },
            );
        }
    }
    if let Some(c) = capture {
        for g in &c.gpus {
            let entry = by_minor.entry(g.minor).or_insert_with(|| GpuSummary {
                minor: g.minor,
                uuid: g.uuid.clone(),
                cuinterpose_locked,
                ..GpuSummary::default()
            });
            merge_gpu_device_info(entry, g);
        }
    }
    for proc in processes {
        if let Some(gpu) = &proc.gpu {
            for att in &gpu.attachments {
                let entry = by_minor.entry(att.gpu_minor).or_insert_with(|| GpuSummary {
                    minor: att.gpu_minor,
                    uuid: att.gpu_uuid.clone(),
                    cuinterpose_locked,
                    ..GpuSummary::default()
                });
                entry.attached_processes.push(GpuAttachedProcess {
                    pid: proc.pid,
                    comm: proc.comm.clone(),
                    vram_bytes: att.vram_bytes,
                    cuda_checkpoint_host_delta_bytes: gpu.cuda_checkpoint_host_delta_bytes,
                });
            }
        }
    }
    by_minor.into_values().collect()
}

fn merge_gpu_device_info(summary: &mut GpuSummary, info: &GpuDeviceInfo) {
    if !info.uuid.is_empty() {
        summary.uuid = info.uuid.clone();
    }
    if !info.name.is_empty() {
        summary.name = info.name.clone();
    }
    if info.total_vram_bytes > 0 {
        summary.total_vram_bytes = info.total_vram_bytes;
    }
    if info.used_vram_bytes > 0 {
        summary.used_vram_bytes = info.used_vram_bytes;
    }
    if !info.pci_bus_id.is_empty() {
        summary.pci_bus_id = info.pci_bus_id.clone();
    }
}

fn read_health(image_dir: &Path, revision_dir: Option<&Path>) -> HealthReport {
    let mut health = HealthReport {
        dump_log_tail: read_tail(&image_dir.join("dump.log"), 8192),
        server_log_tail: read_tail(&image_dir.join("server.log"), 8192),
        ..HealthReport::default()
    };
    if let Some(rev) = revision_dir {
        if let Ok(restores) = fs::read_to_string(rev.join("restores")) {
            health.restores = restores
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect();
        }
        let condemned_dir = rev.join("condemned");
        if let Ok(entries) = fs::read_dir(&condemned_dir) {
            for entry in entries.flatten() {
                if !entry.path().is_dir() {
                    continue;
                }
                let id = entry.file_name().to_string_lossy().into_owned();
                let summary = fs::read_to_string(entry.path().join("restores")).unwrap_or_default();
                let restore_log_tail = read_tail(&entry.path().join("restore.log"), 4096);
                health.condemned.push(CondemnedEntry {
                    image_id: id,
                    summary,
                    restore_log_tail,
                });
            }
        }
    }
    health
}

fn read_tail(path: &Path, max_bytes: usize) -> String {
    let Ok(mut file) = File::open(path) else {
        return String::new();
    };
    let Ok(len) = file.metadata().map(|m| m.len()) else {
        return String::new();
    };
    let start = len.saturating_sub(max_bytes as u64);
    let _ = file.seek(SeekFrom::Start(start));
    let mut buf = Vec::new();
    let _ = file.read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

fn dir_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    fs::read_dir(path)
        .ok()
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| dir_bytes(&entry.path()))
                .sum()
        })
        .unwrap_or(0)
}

fn compute_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let len = data.len() as f64;
    let mut entropy = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / len;
            entropy -= p * p.log2();
        }
    }
    entropy
}

fn extract_strings(data: &[u8], min_len: usize, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for &b in data {
        if (0x20..=0x7e).contains(&b) {
            cur.push(b);
        } else {
            if cur.len() >= min_len {
                out.push(String::from_utf8_lossy(&cur[..cur.len().min(96)]).into_owned());
                if out.len() >= limit {
                    return out;
                }
            }
            cur.clear();
        }
    }
    if cur.len() >= min_len && out.len() < limit {
        out.push(String::from_utf8_lossy(&cur[..cur.len().min(96)]).into_owned());
    }
    out
}

fn format_hex_preview(data: &[u8], max_bytes: usize) -> String {
    let start = data
        .iter()
        .position(|&b| b != 0)
        .map(|i| (i / 16) * 16)
        .unwrap_or(0);
    let slice = &data[start..(start + max_bytes).min(data.len())];
    let mut out = String::new();
    for (row, chunk) in slice.chunks(16).enumerate() {
        let addr = start + row * 16;
        out.push_str(&format!("{addr:08x}: "));
        for i in 0..16 {
            if let Some(b) = chunk.get(i) {
                out.push_str(&format!("{b:02x} "));
            } else {
                out.push_str("   ");
            }
        }
        out.push(' ');
        for &b in chunk {
            let ch = if (0x20..=0x7e).contains(&b) {
                b as char
            } else {
                '.'
            };
            out.push(ch);
        }
        out.push('\n');
    }
    out
}
