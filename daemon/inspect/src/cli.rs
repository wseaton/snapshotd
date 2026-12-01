//! CLI entry point shared by `snapshotd inspect` and the standalone
//! `snapshotd-inspect` binary.

use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Args;

use crate::report::{self, DiffReport, SnapshotReport};
use crate::server;

#[derive(Clone, Debug, Args)]
pub struct InspectArgs {
    /// Checkpoint directory (<revision>, <revision>/image, or img/) or exported report JSON.
    /// Optional when --demo is passed.
    pub path: Option<PathBuf>,

    /// Compare against a second checkpoint directory or exported report JSON.
    #[arg(long)]
    pub diff: Option<PathBuf>,

    /// Print the full SnapshotReport as JSON to stdout.
    #[arg(long)]
    pub json: bool,

    /// Write a portable SnapshotReport JSON file (typically < 2 MiB) for offline viewing.
    #[arg(long)]
    pub export: Option<PathBuf>,

    /// Write a self-contained single-file HTML viewer with the report embedded.
    #[arg(long)]
    pub html: Option<PathBuf>,

    /// Serve the interactive browser UI on this address (e.g. 127.0.0.1:8080).
    #[arg(long)]
    pub serve: Option<SocketAddr>,

    /// Use a built-in synthetic 4-GPU vLLM TP=4 checkpoint report to preview the UI.
    #[arg(long)]
    pub demo: bool,

    /// Maximum VMAs to show in the terminal summary.
    #[arg(long, default_value_t = 10)]
    pub top: usize,
}

pub async fn run(args: InspectArgs) -> Result<()> {
    let (report, image_dir) = if args.demo {
        (report::demo_report(), None)
    } else {
        let Some(path) = &args.path else {
            bail!("pass a checkpoint directory / JSON report, or --demo");
        };
        report::load_or_analyze(path)?
    };

    if let Some(other_path) = &args.diff {
        let (other, _) = report::load_or_analyze(other_path)?;
        let diff = report::diff(&report, &other);
        if args.json {
            println!("{}", serde_json::to_string_pretty(&diff)?);
        } else {
            print_diff(&diff);
        }
        return Ok(());
    }

    if let Some(export_path) = &args.export {
        let bytes = serde_json::to_vec_pretty(&report)?;
        fs::write(export_path, bytes)
            .with_context(|| format!("write {}", export_path.display()))?;
        eprintln!("wrote JSON report to {}", export_path.display());
    }

    if let Some(html_path) = &args.html {
        let html = server::render_standalone_html(&report)?;
        fs::write(html_path, html).with_context(|| format!("write {}", html_path.display()))?;
        eprintln!("wrote standalone HTML viewer to {}", html_path.display());
    }

    if let Some(addr) = args.serve {
        return server::serve(addr, report, image_dir).await;
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if args.export.is_none() && args.html.is_none() {
        print_summary(&report, args.top);
    }

    Ok(())
}

pub fn print_summary(r: &SnapshotReport, top: usize) {
    let s = &r.summary;
    println!("Snapshot: {}", r.source_path);
    if let Some(id) = &r.meta.image_id {
        println!("Image ID: {id}");
    }
    println!(
        "Disk: {}  |  Dumped VMAs: {} (Host: {}, GPU staged: {}, Shared: {})",
        fmt_bytes(s.total_disk_bytes),
        fmt_bytes(s.total_dumped_vma_bytes),
        fmt_bytes(s.host_dumped_bytes),
        fmt_bytes(s.gpu_dumped_bytes),
        fmt_bytes(s.shared_dumped_bytes),
    );
    println!(
        "Processes: {} total ({} host-only, {} CUDA), {} threads  |  GPUs: {} (pre-ckpt VRAM: {})",
        s.host_process_count,
        s.host_process_count.saturating_sub(s.cuda_process_count),
        s.cuda_process_count,
        s.total_thread_count,
        r.gpus.len(),
        fmt_bytes(s.total_pre_checkpoint_vram_bytes),
    );

    if !r.gpus.is_empty() {
        println!("\nGPUs:");
        for g in &r.gpus {
            let procs: Vec<String> = g
                .attached_processes
                .iter()
                .map(|p| format!("pid {} {} ({})", p.pid, p.comm, fmt_bytes(p.vram_bytes)))
                .collect();
            let lock = if g.cuinterpose_locked {
                " [cuInterpose minor-locked]"
            } else {
                ""
            };
            println!(
                "  nvidia{}  {}  {}{}",
                g.minor,
                if g.name.is_empty() { &g.uuid } else { &g.name },
                if procs.is_empty() {
                    "(no attachments)".to_string()
                } else {
                    procs.join(", ")
                },
                lock
            );
        }
    }

    println!(
        "\n{:>7}  {:>5}  {:>10}  {:>10}  {:>10}  {:>4}  PROCESS",
        "PID", "TYPE", "HOST", "GPU", "SHARED", "FDS"
    );
    for p in &r.processes {
        println!(
            "{:>7}  {:>5}  {:>10}  {:>10}  {:>10}  {:>4}  {}",
            p.pid,
            if p.is_cuda { "CUDA" } else { "HOST" },
            fmt_bytes(p.host.host_dumped_bytes),
            fmt_bytes(p.host.gpu_dumped_bytes),
            fmt_bytes(p.host.shared_dumped_bytes),
            p.host.fds.len(),
            p.comm,
        );
    }

    let mut all_vmas: Vec<(u32, &str, &report::VmaReport)> = r
        .processes
        .iter()
        .flat_map(|p| p.host.vmas.iter().map(move |v| (p.pid, p.comm.as_str(), v)))
        .filter(|(_, _, v)| v.dumped_bytes > 0)
        .collect();
    all_vmas.sort_by_key(|a| std::cmp::Reverse(a.2.dumped_bytes));
    if !all_vmas.is_empty() && top > 0 {
        println!("\nTop {top} dumped VMAs:");
        for (pid, comm, v) in all_vmas.into_iter().take(top) {
            println!(
                "  {:>10}  [{:<6}] {:<15} pid {:<6} ({})  {}",
                fmt_bytes(v.dumped_bytes),
                v.domain,
                v.category,
                pid,
                comm,
                v.path
            );
        }
    }

    if !r.health.warnings.is_empty() {
        println!("\nWarnings:");
        for w in &r.health.warnings {
            println!("  - {w}");
        }
    }
}

fn print_diff(d: &DiffReport) {
    println!("Diff: {} -> {}", d.left_path, d.right_path);
    println!(
        "  Total disk: {}  |  Host: {}  |  GPU: {}  |  Shared: {}  |  Pre-ckpt VRAM: {}",
        fmt_delta(d.total_disk_delta),
        fmt_delta(d.host_dumped_delta),
        fmt_delta(d.gpu_dumped_delta),
        fmt_delta(d.shared_dumped_delta),
        fmt_delta(d.vram_delta),
    );
    println!(
        "\n{:>7}  {:>5}  {:>9}  {:>11}  {:>11}  {:>11}  PROCESS",
        "PID", "TYPE", "STATUS", "HOST Δ", "GPU Δ", "TOTAL Δ"
    );
    for p in &d.process_diffs {
        println!(
            "{:>7}  {:>5}  {:>9}  {:>11}  {:>11}  {:>11}  {}",
            p.pid,
            if p.is_cuda { "CUDA" } else { "HOST" },
            p.status,
            fmt_delta(p.host_delta),
            fmt_delta(p.gpu_delta),
            fmt_delta(p.total_delta),
            p.comm,
        );
    }
}

fn fmt_bytes(n: u64) -> String {
    let mut v = n as f64;
    let units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut i = 0;
    while v >= 1024.0 && i < units.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else if v >= 100.0 {
        format!("{v:.1} {}", units[i])
    } else {
        format!("{v:.2} {}", units[i])
    }
}

fn fmt_delta(n: i64) -> String {
    if n == 0 {
        return "0 B".to_string();
    }
    let sign = if n > 0 { "+" } else { "-" };
    format!("{sign}{}", fmt_bytes(n.unsigned_abs()))
}
