pub mod capture;
pub mod cli;
pub mod criu;
pub mod report;
pub mod server;

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::PathBuf;

    use crate::capture::{
        CaptureMetadata, CapturePhase, CudaProcessCapture, CudaSharedAllocation, CudaStagedVma,
        GpuDeviceInfo, GpuProcessAttachment,
    };
    use crate::criu::{
        self, CoreEntry, DumpStatsEntry, FdinfoEntry, FileEntry, IMG_COMMON_MAGIC,
        IMG_SERVICE_MAGIC, MM_MAGIC, MmEntry, PAGE_SIZE, PSTREE_MAGIC, PagemapEntry, PagemapHead,
        PstreeEntry, RegFileEntry, STATS_MAGIC, StatsEntry, TaskCoreEntry, VmaEntry, fd_types,
        vma_status,
    };
    use crate::report;
    use crate::server;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "snapshotd-inspect-test-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn build_synthetic_checkpoint(with_capture_json: bool) -> PathBuf {
        let rev = temp_dir(if with_capture_json {
            "with-capture"
        } else {
            "legacy-heuristic"
        });
        let image = rev.join("image");
        let img = image.join("img");
        let shm = image.join("shm");
        fs::create_dir_all(&img).unwrap();
        fs::create_dir_all(&shm).unwrap();

        fs::write(
            image.join("manifest.json"),
            serde_json::json!({
                "image": "11111111-2222-3333-4444-555555555555",
                "root": 10,
                "gpus": [{ "uuid": "GPU-00000000-0000-0000-0000-000000000000", "minor": 0 }],
                "address": "10.0.0.5",
                "environment": { "driver": "580.65.06", "kernel": "6.8.0" }
            })
            .to_string(),
        )
        .unwrap();

        fs::write(shm.join("vllm-ring"), vec![0u8; 8192]).unwrap();
        fs::write(
            image.join("dump.log"),
            "(00.01) Dumping finished successfully\n",
        )
        .unwrap();
        fs::write(
            rev.join("restores"),
            "11111111-2222-3333-4444-555555555555 pod/a ok\n",
        )
        .unwrap();

        // pstree.img: PID 10 (host-only API server) -> PID 20 (CUDA worker)
        criu::write_messages(
            &img.join("pstree.img"),
            IMG_COMMON_MAGIC,
            PSTREE_MAGIC,
            &[
                PstreeEntry {
                    pid: 10,
                    ppid: 1,
                    pgid: 10,
                    sid: 10,
                    threads: vec![10, 11],
                },
                PstreeEntry {
                    pid: 20,
                    ppid: 10,
                    pgid: 10,
                    sid: 10,
                    threads: vec![20, 21, 22],
                },
            ],
        )
        .unwrap();

        criu::write_messages(
            &img.join("core-10.img"),
            IMG_COMMON_MAGIC,
            criu::CORE_MAGIC,
            &[CoreEntry {
                mtype: 1,
                tc: Some(TaskCoreEntry {
                    task_state: 1,
                    exit_code: 0,
                    personality: 0,
                    flags: 0,
                    comm: "api-server".into(),
                }),
            }],
        )
        .unwrap();
        criu::write_messages(
            &img.join("core-20.img"),
            IMG_COMMON_MAGIC,
            criu::CORE_MAGIC,
            &[CoreEntry {
                mtype: 1,
                tc: Some(TaskCoreEntry {
                    task_state: 1,
                    exit_code: 0,
                    personality: 0,
                    flags: 0,
                    comm: "worker-tp0".into(),
                }),
            }],
        )
        .unwrap();

        // files.img: file id 1 = python3, id 2 = /dev/nvidia0, id 3 = libtorch_cuda.so
        criu::write_messages(
            &img.join("files.img"),
            IMG_COMMON_MAGIC,
            criu::FILES_MAGIC,
            &[
                FileEntry {
                    r#type: fd_types::REG,
                    id: 1,
                    reg: Some(RegFileEntry {
                        id: 1,
                        flags: 0,
                        pos: 0,
                        name: "/usr/bin/python3".into(),
                        mnt_id: Some(1),
                        size: Some(4096),
                    }),
                    isk: None,
                    usk: None,
                    memfd: None,
                },
                FileEntry {
                    r#type: fd_types::REG,
                    id: 2,
                    reg: Some(RegFileEntry {
                        id: 2,
                        flags: 0,
                        pos: 0,
                        name: "/dev/nvidia0".into(),
                        mnt_id: Some(1),
                        size: Some(0),
                    }),
                    isk: None,
                    usk: None,
                    memfd: None,
                },
                FileEntry {
                    r#type: fd_types::REG,
                    id: 3,
                    reg: Some(RegFileEntry {
                        id: 3,
                        flags: 0,
                        pos: 0,
                        name: "/usr/lib/libtorch_cuda.so".into(),
                        mnt_id: Some(1),
                        size: Some(16384),
                    }),
                    isk: None,
                    usk: None,
                    memfd: None,
                },
            ],
        )
        .unwrap();

        // fdinfo-20.img has /dev/nvidia0 open
        criu::write_messages(
            &img.join("fdinfo-20.img"),
            IMG_COMMON_MAGIC,
            criu::FDINFO_MAGIC,
            &[FdinfoEntry {
                id: 2,
                flags: 0,
                r#type: fd_types::REG,
                fd: 7,
            }],
        )
        .unwrap();

        // mm-10.img (4 pages heap) and mm-20.img (8 pages GPU-staged anon + 2 pages dirty .so)
        criu::write_messages(
            &img.join("mm-10.img"),
            IMG_COMMON_MAGIC,
            MM_MAGIC,
            &[MmEntry {
                start_stack: 0,
                exe_file_id: 1,
                vmas: vec![VmaEntry {
                    start: 0x1000_0000,
                    end: 0x1000_4000,
                    pgoff: 0,
                    shmid: 0,
                    prot: 3,
                    flags: 2,
                    status: vma_status::AREA_REGULAR | vma_status::AREA_HEAP,
                    fd: 0,
                }],
            }],
        )
        .unwrap();
        criu::write_pagemap(
            &img.join("pagemap-10.img"),
            &PagemapHead { pages_id: 1 },
            &[PagemapEntry {
                vaddr: 0x1000_0000,
                nr_pages: 4,
                in_parent: None,
                flags: None,
                nr_pages_64: None,
            }],
        )
        .unwrap();
        fs::write(
            img.join("pages-1.img"),
            vec![0x41u8; (4 * PAGE_SIZE) as usize],
        )
        .unwrap();

        criu::write_messages(
            &img.join("mm-20.img"),
            IMG_COMMON_MAGIC,
            MM_MAGIC,
            &[MmEntry {
                start_stack: 0,
                exe_file_id: 1,
                vmas: vec![
                    VmaEntry {
                        start: 0x2000_0000,
                        end: 0x2000_8000,
                        pgoff: 0,
                        shmid: 0,
                        prot: 3,
                        flags: 2,
                        status: vma_status::AREA_REGULAR | vma_status::ANON_PRIVATE,
                        fd: 0,
                    },
                    VmaEntry {
                        start: 0x3000_0000,
                        end: 0x3000_2000,
                        pgoff: 0,
                        shmid: 0,
                        prot: 3,
                        flags: 2,
                        status: vma_status::AREA_REGULAR | vma_status::FILE_PRIVATE,
                        fd: 3,
                    },
                ],
            }],
        )
        .unwrap();
        criu::write_pagemap(
            &img.join("pagemap-20.img"),
            &PagemapHead { pages_id: 2 },
            &[
                PagemapEntry {
                    vaddr: 0x2000_0000,
                    nr_pages: 0,
                    in_parent: None,
                    flags: Some(4),
                    nr_pages_64: Some(8),
                },
                PagemapEntry {
                    vaddr: 0x3000_0000,
                    nr_pages: 0,
                    in_parent: None,
                    flags: Some(4),
                    nr_pages_64: Some(2),
                },
            ],
        )
        .unwrap();
        let mut pages2 = File::create(img.join("pages-2.img")).unwrap();
        // 4 zero pages + 4 non-zero pages (first with printable marker) + 2 pages dirty .so
        pages2
            .write_all(&vec![0u8; (4 * PAGE_SIZE) as usize])
            .unwrap();
        let mut non_zero = vec![0x2au8; (4 * PAGE_SIZE) as usize];
        non_zero[..24].copy_from_slice(b"CUDA_CHECKPOINT_MARKER!!");
        pages2.write_all(&non_zero).unwrap();
        pages2
            .write_all(&vec![0x55u8; (2 * PAGE_SIZE) as usize])
            .unwrap();

        criu::write_messages(
            &img.join("stats-dump"),
            IMG_SERVICE_MAGIC,
            STATS_MAGIC,
            &[StatsEntry {
                dump: Some(DumpStatsEntry {
                    freezing_time: 1000,
                    frozen_time: 5000,
                    memdump_time: 3000,
                    memwrite_time: 2000,
                    pages_scanned: 20,
                    pages_skipped_parent: 0,
                    pages_written: 14,
                    irmap_resolve: None,
                    pages_lazy: 0,
                }),
                restore: None,
            }],
        )
        .unwrap();

        if with_capture_json {
            CaptureMetadata {
                schema_version: CaptureMetadata::SCHEMA_VERSION,
                captured_at_unix_s: 1_764_614_000,
                gpus: vec![GpuDeviceInfo {
                    minor: 0,
                    uuid: "GPU-00000000-0000-0000-0000-000000000000".into(),
                    name: "NVIDIA H200".into(),
                    total_vram_bytes: 141 << 30,
                    used_vram_bytes: 512 << 20,
                    pci_bus_id: "00000000:1b:00.0".into(),
                }],
                cuda_processes: vec![CudaProcessCapture {
                    pod_pid: 20,
                    host_pid: 9020,
                    comm: "worker-tp0".into(),
                    cmdline: "python3 worker.py".into(),
                    attachments: vec![GpuProcessAttachment {
                        gpu_minor: 0,
                        gpu_uuid: "GPU-00000000-0000-0000-0000-000000000000".into(),
                        vram_bytes: 512 << 20,
                    }],
                    host_anon_before_bytes: 2 * PAGE_SIZE,
                    host_anon_after_bytes: 10 * PAGE_SIZE,
                    staged_vmas: vec![CudaStagedVma {
                        start: 0x2000_0000,
                        end: 0x2000_8000,
                        delta_anon_bytes: 8 * PAGE_SIZE,
                    }],
                }],
                shared_allocations: vec![CudaSharedAllocation {
                    kind: "VMM".into(),
                    size_bytes: 64 << 20,
                    pids: vec![20],
                    description: "test vmm".into(),
                }],
                phases: vec![CapturePhase {
                    name: "CudaCheckpoint".into(),
                    start_ms: 10.0,
                    duration_ms: 42.5,
                }],
            }
            .save(&image)
            .unwrap();
        }

        rev
    }

    #[test]
    fn analyzes_host_and_gpu_separation_with_capture_metadata() {
        let rev = build_synthetic_checkpoint(true);
        let (r, image_dir) = report::load_or_analyze(&rev).unwrap();
        assert!(r.meta.has_capture_metadata);
        assert_eq!(r.summary.host_process_count, 2);
        assert_eq!(r.summary.cuda_process_count, 1);
        assert_eq!(r.summary.host_dumped_bytes, 6 * PAGE_SIZE);
        assert_eq!(r.summary.gpu_dumped_bytes, 8 * PAGE_SIZE);
        assert_eq!(r.summary.total_pre_checkpoint_vram_bytes, 512 << 20);
        assert_eq!(r.gpus.len(), 1);
        assert_eq!(r.gpus[0].attached_processes.len(), 1);
        assert_eq!(r.gpus[0].attached_processes[0].pid, 20);

        let host_proc = r.processes.iter().find(|p| p.pid == 10).unwrap();
        assert!(!host_proc.is_cuda);
        assert!(host_proc.gpu.is_none());

        let cuda_proc = r.processes.iter().find(|p| p.pid == 20).unwrap();
        assert!(cuda_proc.is_cuda);
        assert_eq!(
            cuda_proc.gpu.as_ref().unwrap().attribution_source,
            "capture"
        );
        assert_eq!(cuda_proc.host.gpu_dumped_bytes, 8 * PAGE_SIZE);
        assert_eq!(cuda_proc.host.host_dumped_bytes, 2 * PAGE_SIZE);

        // Live page probe on the GPU-staged VMA
        let probe =
            report::probe_vma(image_dir.as_ref().unwrap(), 20, 0x2000_0000, 0x2000_8000).unwrap();
        assert_eq!(probe.dumped_bytes, 8 * PAGE_SIZE);
        assert_eq!(probe.zero_pages, 4);
        assert_eq!(probe.non_zero_pages, 4);
        assert!(
            probe
                .strings
                .iter()
                .any(|s| s.contains("CUDA_CHECKPOINT_MARKER"))
        );

        // Standalone HTML embeds the report safely
        let html = server::render_standalone_html(&r).unwrap();
        assert!(html.contains("worker-tp0"));
        assert!(!html.contains("__EMBEDDED_REPORT_JSON__"));

        let _ = fs::remove_dir_all(&rev);
    }

    #[test]
    fn falls_back_to_nvidia_fd_heuristic_without_capture_json() {
        let rev = build_synthetic_checkpoint(false);
        let (r, _) = report::load_or_analyze(&rev).unwrap();
        assert!(!r.meta.has_capture_metadata);
        assert_eq!(r.summary.cuda_process_count, 1);
        let cuda_proc = r.processes.iter().find(|p| p.pid == 20).unwrap();
        assert!(cuda_proc.is_cuda);
        assert_eq!(
            cuda_proc.gpu.as_ref().unwrap().attribution_source,
            "heuristic"
        );
        assert!(r.health.warnings.iter().any(|w| w.contains("capture.json")));
        let _ = fs::remove_dir_all(&rev);
    }

    #[test]
    fn diffs_two_reports() {
        let a = report::demo_report();
        let mut b = a.clone();
        b.processes[2].host.gpu_dumped_bytes += 128 << 20;
        b.processes[2].host.total_dumped_bytes += 128 << 20;
        b.summary.gpu_dumped_bytes += 128 << 20;
        let d = report::diff(&a, &b);
        assert_eq!(d.gpu_dumped_delta, 128 << 20);
        assert_eq!(d.process_diffs[0].pid, 142);
        assert_eq!(d.process_diffs[0].gpu_delta, 128 << 20);
    }
}
