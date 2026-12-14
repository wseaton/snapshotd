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

pub async fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to).with_context(|| format!("create {}", to.display()))?;
    let mut source = from.as_os_str().to_owned();
    source.push("/.");
    run(
        Command::new("cp").arg("-a").arg(source).arg(to),
        &format!("copy {} to {}", from.display(), to.display()),
    )
    .await
}

/// Copy directory tree `from` into `to` while enforcing a strict cumulative
/// regular-file byte budget. Refuses to follow symlinks (copies them as
/// symlinks) and aborts immediately if `max_bytes` would be exceeded.
pub async fn copy_tree_bounded(from: &Path, to: &Path, max_bytes: u64) -> Result<u64> {
    let from = from.to_path_buf();
    let to = to.to_path_buf();
    blocking(move || copy_tree_bounded_sync(&from, &to, max_bytes)).await
}

fn copy_tree_bounded_sync(from: &Path, to: &Path, max_bytes: u64) -> Result<u64> {
    fs::create_dir_all(to).with_context(|| format!("create {}", to.display()))?;
    let mut copied = 0u64;
    copy_dir_bounded(from, to, max_bytes, &mut copied)?;
    Ok(copied)
}

fn copy_dir_bounded(from: &Path, to: &Path, max_bytes: u64, copied: &mut u64) -> Result<()> {
    use std::io::{Read, Write};
    use std::os::unix::fs::PermissionsExt;

    for entry in fs::read_dir(from).with_context(|| format!("read {}", from.display()))? {
        let entry = entry.with_context(|| format!("read entry in {}", from.display()))?;
        let src = entry.path();
        let dst = to.join(entry.file_name());
        let meta = fs::symlink_metadata(&src).with_context(|| format!("stat {}", src.display()))?;
        let ft = meta.file_type();
        if ft.is_dir() {
            fs::create_dir_all(&dst).with_context(|| format!("create {}", dst.display()))?;
            let _ =
                fs::set_permissions(&dst, fs::Permissions::from_mode(meta.permissions().mode()));
            copy_dir_bounded(&src, &dst, max_bytes, copied)?;
        } else if ft.is_symlink() {
            let target =
                fs::read_link(&src).with_context(|| format!("read link {}", src.display()))?;
            std::os::unix::fs::symlink(&target, &dst)
                .with_context(|| format!("symlink {}", dst.display()))?;
        } else if ft.is_file() {
            let declared = meta.len();
            ensure!(
                copied.saturating_add(declared) <= max_bytes,
                "copying {} ({declared} bytes) would exceed byte budget of {max_bytes} bytes",
                src.display()
            );
            let mut reader =
                fs::File::open(&src).with_context(|| format!("open {}", src.display()))?;
            let mut writer =
                fs::File::create(&dst).with_context(|| format!("create {}", dst.display()))?;
            let mut buf = [0u8; 256 * 1024];
            loop {
                let n = reader
                    .read(&mut buf)
                    .with_context(|| format!("read {}", src.display()))?;
                if n == 0 {
                    break;
                }
                *copied = copied.saturating_add(n as u64);
                ensure!(
                    *copied <= max_bytes,
                    "copying {} exceeded byte budget of {max_bytes} bytes",
                    src.display()
                );
                writer
                    .write_all(&buf[..n])
                    .with_context(|| format!("write {}", dst.display()))?;
            }
            let _ =
                fs::set_permissions(&dst, fs::Permissions::from_mode(meta.permissions().mode()));
        }
    }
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

    #[tokio::test]
    async fn copy_tree_bounded_enforces_byte_budget_and_preserves_symlinks() {
        let base = std::env::temp_dir().join(format!("snapshotd-copy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let src = base.join("src");
        let dst = base.join("dst");
        std::fs::create_dir_all(src.join("sub")).unwrap();
        std::fs::write(src.join("a.bin"), vec![1u8; 64]).unwrap();
        std::fs::write(src.join("sub/b.bin"), vec![2u8; 64]).unwrap();
        std::os::unix::fs::symlink("a.bin", src.join("link")).unwrap();

        let copied = super::copy_tree_bounded(&src, &dst, 128).await.unwrap();
        assert_eq!(copied, 128);
        assert_eq!(std::fs::read(dst.join("sub/b.bin")).unwrap().len(), 64);
        assert_eq!(
            std::fs::read_link(dst.join("link")).unwrap(),
            std::path::PathBuf::from("a.bin")
        );

        let dst_over = base.join("dst-over");
        assert!(
            super::copy_tree_bounded(&src, &dst_over, 100)
                .await
                .is_err()
        );
        std::fs::remove_dir_all(base).unwrap();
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
