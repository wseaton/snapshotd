use std::fmt;
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result, ensure};

use crate::{cuda, cuinterpose};
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tokio::time::{Instant, sleep};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostPid(pub i32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PodPid(pub i32);

impl fmt::Display for HostPid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl fmt::Display for PodPid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl HostPid {
    pub fn root(self, path: &str) -> PathBuf {
        PathBuf::from(format!("/proc/{self}/root{path}"))
    }

    pub fn child(self, pid: PodPid) -> Result<HostPid> {
        cuda::children(self.0)
            .into_iter()
            .find(|&child| {
                cuinterpose::namespace_pid(child)
                    .is_ok_and(|inner| i64::from(inner) == i64::from(pid.0))
            })
            .map(HostPid)
            .with_context(|| {
                format!("process {self} has no child that is {pid} in its PID namespace")
            })
    }

    /// `None` on a node without SELinux.
    pub fn selinux_context(self) -> Option<String> {
        let attr = fs::read_to_string(format!("/proc/{self}/attr/current")).ok()?;
        selinux_context(&attr).map(str::to_owned)
    }

    pub async fn reaped(self, within: Duration) -> Result<()> {
        let deadline = Instant::now() + within;
        while Path::new(&format!("/proc/{self}")).exists() {
            ensure!(
                Instant::now() < deadline,
                "process {self} is still there {within:?} after its dump"
            );
            sleep(Duration::from_millis(20)).await;
        }
        Ok(())
    }
}

fn selinux_context(attr: &str) -> Option<&str> {
    let context = attr.trim_end_matches(['\0', '\n']);
    (context.matches(':').count() >= 3 && !context.contains(' ')).then_some(context)
}

/// Kill the complete command group on cancellation, timeout, or completion.
/// The child remains owned by Tokio until it has been reaped.
struct ProcessGroup(u32);
impl Drop for ProcessGroup {
    fn drop(&mut self) {
        // SAFETY: spawn created this process group; a negative ID targets it.
        unsafe {
            libc::kill(-(self.0 as i32), libc::SIGKILL);
        }
    }
}

pub async fn run(command: &mut Command, what: &str) -> Result<()> {
    run_within(command, what, Duration::from_secs(900)).await
}

async fn run_within(command: &mut Command, what: &str, within: Duration) -> Result<()> {
    command.as_std_mut().process_group(0);
    let child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("start {what}"))?;
    let _group = ProcessGroup(child.id().context("child has no process ID")?);
    let output = tokio::time::timeout(within, child.wait_with_output())
        .await
        .with_context(|| format!("{what} timed out after {within:?}"))?
        .with_context(|| format!("wait for {what}"))?;
    ensure!(
        output.status.success(),
        "{what} failed ({}): {}{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

pub async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || span.in_scope(work)).await?
}

#[cfg(test)]
mod tests {
    use std::process::{Command, Stdio};

    use crate::node::process::{HostPid, PodPid, selinux_context};

    fn sleeper() -> std::process::Child {
        Command::new("sleep")
            .arg("30")
            .stdout(Stdio::null())
            .spawn()
            .unwrap()
    }

    #[test]
    fn a_child_is_found_by_its_pid_in_the_namespace() {
        let mut child = sleeper();
        let own = HostPid(std::process::id() as i32);
        let pid = child.id() as i32;
        assert_eq!(own.child(PodPid(pid)).unwrap(), HostPid(pid));
        assert!(own.child(PodPid(0)).is_err());
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(own.child(PodPid(pid)).is_err());
        assert!(HostPid(i32::MAX).child(PodPid(1)).is_err());
    }

    #[test]
    fn only_an_selinux_context_is_taken_from_a_process_label() {
        assert_eq!(
            selinux_context("system_u:system_r:container_t:s0:c9,c39\0"),
            Some("system_u:system_r:container_t:s0:c9,c39")
        );
        assert_eq!(
            selinux_context("system_u:system_r:spc_t:s0\n"),
            Some("system_u:system_r:spc_t:s0")
        );
        assert_eq!(
            selinux_context("cri-containerd.apparmor.d (enforce)\n"),
            None
        );
        assert_eq!(selinux_context("unconfined\n"), None);
        assert_eq!(selinux_context("kernel"), None);
        assert_eq!(selinux_context(""), None);
    }

    #[tokio::test]
    async fn a_killed_process_is_reaped_only_once_its_parent_waits() {
        let mut child = sleeper();
        let pid = HostPid(child.id() as i32);
        child.kill().unwrap();
        let reaper = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            child.wait().unwrap();
        });
        let started = std::time::Instant::now();
        pid.reaped(std::time::Duration::from_secs(30))
            .await
            .unwrap();
        assert!(started.elapsed() >= std::time::Duration::from_millis(150));
        reaper.join().unwrap();
    }

    async fn cancellation_check(cancel: bool) {
        let path =
            std::env::temp_dir().join(format!("snapshotd-process-{}-{cancel}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let target = path.clone();
        let task = tokio::spawn(async move {
            let mut command = tokio::process::Command::new("sh");
            command
                .args(["-c", "sleep 30 & echo $! > \"$1\"; wait", "sh"])
                .arg(target);
            super::run_within(
                &mut command,
                "blocked command",
                std::time::Duration::from_millis(500),
            )
            .await
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let pid: i32 = loop {
            if let Some(pid) = std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| s.trim().parse().ok())
            {
                break pid;
            }
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        };
        if cancel {
            task.abort();
        }
        let outcome = task.await;
        if !cancel {
            assert!(format!("{:#}", outcome.unwrap().unwrap_err()).contains("timed out"));
        }
        loop {
            let running = std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .is_ok_and(|stat| !stat.contains(") Z "));
            if !running {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "descendant survived cancellation"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn a_timeout_kills_the_commands_descendants() {
        cancellation_check(false).await;
    }

    #[tokio::test]
    async fn dropping_an_operation_kills_the_commands_descendants() {
        cancellation_check(true).await;
    }
}
