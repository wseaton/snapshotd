//! Bind-mount a host directory into a container's mount namespace using
//! `open_tree(OPEN_TREE_CLONE)` -> `setns` -> `move_mount`.
use std::fs::{self, File};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd};
use std::path::PathBuf;

use anyhow::{Context, Result};
use rustix::fs::CWD;
use rustix::mount::{MoveMountFlags, OpenTreeFlags, move_mount, open_tree};
use rustix::thread::{LinkNameSpaceType, move_into_link_name_space};

#[derive(clap::Args)]
pub struct Args {
    /// Host PID of a process in the container.
    #[arg(long)]
    pid: i32,
    /// Directory in this mount namespace.
    #[arg(long)]
    source: PathBuf,
    /// Where it appears in the container; created if missing.
    #[arg(long)]
    target: PathBuf,
}

pub fn run(args: &Args) -> Result<()> {
    let tree = open_tree(
        CWD,
        &args.source,
        OpenTreeFlags::OPEN_TREE_CLONE
            | OpenTreeFlags::OPEN_TREE_CLOEXEC
            | OpenTreeFlags::AT_RECURSIVE,
    )
    .with_context(|| format!("clone the mount at {}", args.source.display()))?;
    // Seal the detached clone before exposing it, including nested mounts.
    // Changing this clone leaves the daemon's source mount writable.
    read_only(tree.as_fd()).context("make the injected mount recursively read-only")?;
    let namespace = File::open(format!("/proc/{}/ns/mnt", args.pid))
        .with_context(|| format!("open the mount namespace of process {}", args.pid))?;
    move_into_link_name_space(namespace.as_fd(), Some(LinkNameSpaceType::Mount))
        .context("enter the container's mount namespace")?;
    fs::create_dir_all(&args.target)
        .with_context(|| format!("create {} in the container", args.target.display()))?;
    move_mount(
        tree.as_fd(),
        "",
        CWD,
        &args.target,
        MoveMountFlags::MOVE_MOUNT_F_EMPTY_PATH,
    )
    .with_context(|| format!("mount at {} in the container", args.target.display()))
}

fn read_only(tree: BorrowedFd<'_>) -> std::io::Result<()> {
    let attributes = libc::mount_attr {
        attr_set: libc::MOUNT_ATTR_RDONLY,
        attr_clr: 0,
        propagation: 0,
        userns_fd: 0,
    };
    // SAFETY: tree is a live mount fd; the empty C string and initialized
    // mount_attr remain valid throughout the syscall. No pointers are retained.
    let result = unsafe {
        libc::syscall(
            libc::SYS_mount_setattr,
            tree.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH | libc::AT_RECURSIVE,
            &attributes,
            std::mem::size_of::<libc::mount_attr>(),
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}
