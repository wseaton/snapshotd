use std::fs;
use std::os::fd::AsRawFd;
use std::path::Path;

use anyhow::{Context, Result};
use tokio::process::Command;
use tracing::warn;

use crate::node::layout::TOOLS;
use crate::node::process::{self, HostPid};

/// ```text
/// nsenter (node's cgroup namespace) ─► unshare (mounts) ─► mount cgroup2,
///   join the pod's cgroup ─► nsenter (all of the pod's namespaces) ─► criu
/// ```
pub fn command(init: HostPid, action: &str) -> Command {
    let enter = format!(
        "mount -t cgroup2 none /mnt \
         && echo $$ > \"/mnt$(sed -n 's/^0:://p' /proc/{init}/cgroup)/cgroup.procs\" \
         && exec nsenter -t {init} -a -- \"$@\""
    );
    let mut command = Command::new("nsenter");
    command
        .args(["-t", "1", "-C", "--", "unshare", "-m", "--"])
        .args(["sh", "-c", &enter, "sh"])
        .arg(format!("{TOOLS}/criu"))
        .arg(action)
        .env("LD_LIBRARY_PATH", format!("{TOOLS}/lib"))
        .args(["--libdir", &format!("{TOOLS}/criu-plugins")])
        .args(["--manage-cgroups=ignore", "--network-lock", "skip"])
        .args(["--tcp-established", "--ext-unix-sk"])
        .args(["--file-locks", "--link-remap", "-v4"]);
    command
}

/// CRIU writes through the node's directory fd, while the donor sees only the
/// read-only mount. The descriptor is inherited only by this command's child.
pub fn dump_directory(command: &mut Command, image: &Path) -> Result<()> {
    let directory = fs::File::open(image).context("open CRIU dump directory")?;
    command.args(["-D", &format!("/proc/self/fd/{}", directory.as_raw_fd())]);
    // SAFETY: fcntl is async-signal-safe; the closure owns the directory across
    // spawn. Clearing CLOEXEC affects only the forked child's descriptor flags.
    unsafe {
        command.pre_exec(move || {
            rustix::io::fcntl_setfd(&directory, rustix::io::FdFlags::empty())
                .map_err(std::io::Error::from)
        });
    }
    Ok(())
}

pub async fn run(command: &mut Command, what: &str, log: &Path) -> Result<()> {
    let outcome = process::run(command, what).await;
    if outcome.is_err() {
        for line in errors(&fs::read_to_string(log).unwrap_or_default()) {
            warn!("criu: {}", line.trim());
        }
    }
    outcome
}

fn errors(log: &str) -> Vec<&str> {
    let lines: Vec<&str> = log.lines().collect();
    let errors: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|line| line.contains("Error"))
        .collect();
    if errors.is_empty() {
        lines[lines.len().saturating_sub(5)..].to_vec()
    } else {
        errors
    }
}

#[cfg(test)]
mod tests {
    use crate::node::criu::errors;

    #[tokio::test]
    async fn dump_directory_survives_exec_without_changing_the_workload_mount() {
        let dir = std::env::temp_dir().join(format!("snapshotd-dump-fd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut command = tokio::process::Command::new("sh");
        command.args(["-c", "printf image > \"$2/pages.img\"", "sh"]);
        super::dump_directory(&mut command, &dir).unwrap();
        let output = command.output().await.unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(std::fs::read(dir.join("pages.img")).unwrap(), b"image");
        drop(command);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_log_is_cut_down_to_its_errors() {
        let log = "(00.001) Warn  (criu/x.c:1): a\n(00.002) Error (criu/y.c:2): first\n(00.003) fine\n(00.004) Error (criu/z.c:3): second\n";
        assert_eq!(
            errors(log),
            [
                "(00.002) Error (criu/y.c:2): first",
                "(00.004) Error (criu/z.c:3): second"
            ]
        );
        let quiet = "one\ntwo\nthree\nfour\nfive\nsix\n";
        assert_eq!(errors(quiet), ["two", "three", "four", "five", "six"]);
        assert!(errors("").is_empty());
    }
}
