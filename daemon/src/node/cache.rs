//! Explicitly preserved, pod-private compilation cache.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

use super::process::HostPid;

/// A single archive retains owner, modes, timestamps, symlinks and empty
/// directories through encryption and peer transfer (which transport files).
pub async fn capture(source: &Path, archive: &Path, budget: u64) -> Result<()> {
    regular_tree(source)?;
    let mut child = Command::new("tar")
        .args(["--create", "--format=posix", "--file=-", "--directory"])
        .arg(source)
        .arg(".")
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let mut input = child
        .stdout
        .take()
        .context("tar stdout")?
        .take(budget.saturating_add(1));
    let mut output = tokio::fs::File::create(archive).await?;
    let copied = tokio::io::copy(&mut input, &mut output).await?;
    if copied > budget {
        child.kill().await?;
        anyhow::bail!("compilation cache archive exceeded checkpoint byte budget {budget}");
    }
    ensure!(
        child.wait().await?.success(),
        "archive compilation cache failed"
    );
    output.flush().await?;
    Ok(())
}

fn regular_tree(directory: &Path) -> Result<()> {
    use std::os::unix::fs::FileTypeExt;
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            regular_tree(&entry.path())?;
        } else {
            ensure!(
                // vLLM puts multiprocessing sockets under TMPDIR. GNU tar
                // skips socket inodes; CRIU recreates their live endpoints.
                kind.is_file() || kind.is_symlink() || kind.is_socket(),
                "cache contains a device or FIFO"
            );
        }
    }
    Ok(())
}

pub async fn restore(archive: &Path, destination: &Path) -> Result<()> {
    super::process::run(
        Command::new("tar")
            .args([
                "--extract",
                "--same-owner",
                "--same-permissions",
                "--delay-directory-restore",
                "--file",
            ])
            .arg(archive)
            .arg("--directory")
            .arg(destination),
        "restore compilation cache",
    )
    .await
}

fn path(value: &str) -> Result<&Path> {
    ensure!(
        value.starts_with('/')
            && value
                .split('/')
                .skip(1)
                .all(|c| !c.is_empty() && c != "." && c != ".."),
        "cache directory must be an absolute, normalized non-root path"
    );
    let path = Path::new(value);
    for reserved in ["/proc", "/sys", "/dev", "/run/snapshotd"] {
        ensure!(
            !path.starts_with(reserved) && !Path::new(reserved).starts_with(path),
            "cache directory overlaps a reserved runtime path"
        );
    }
    Ok(path)
}

/// Only a complete, unshared emptyDir may be restored. External artifact mounts
/// remain read-only; subpaths and nested mounts cannot be overwritten as caches.
pub fn validate(config: &Value, value: &str) -> Result<()> {
    let target = path(value)?;
    let mounts = config["container"]["volumeMounts"]
        .as_array()
        .context("cache volume mounts")?;
    let exact: Vec<_> = mounts.iter().filter(|m| m["mountPath"] == value).collect();
    ensure!(
        exact.len() == 1,
        "cache directory must be an exact volume mount"
    );
    let mount = exact[0];
    ensure!(
        mount["readOnly"] != true && mount["subPath"].is_null() && mount["subPathExpr"].is_null(),
        "cache mount must be writable without a subPath"
    );
    let volumes = config["volumes"].as_array().context("cache volumes")?;
    let volume = volumes
        .iter()
        .find(|v| v["name"] == mount["name"])
        .context("cache volume missing")?;
    ensure!(
        volume["emptyDir"].is_object(),
        "cache must use a pod-private emptyDir"
    );
    for other in mounts {
        if std::ptr::eq(other, mount) {
            continue;
        }
        let other_path = Path::new(other["mountPath"].as_str().context("mount path")?);
        ensure!(
            other["name"] != mount["name"]
                && !other_path.starts_with(target)
                && !target.starts_with(other_path),
            "cache mount must not alias or overlap another mount"
        );
    }
    for init in config["pod"]["initContainers"]
        .as_array()
        .into_iter()
        .flatten()
    {
        ensure!(
            init["restartPolicy"] != "Always"
                || !init["volumeMounts"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|m| m["name"] == mount["name"]),
            "cache cannot be shared with a running sidecar"
        );
    }
    Ok(())
}

/// Check each component through the workload root, without following a workload
/// symlink into the host. Called after the server stops and before restore.
pub fn directory(init: HostPid, value: &str) -> Result<PathBuf> {
    path(value)?;
    let mut directory = init.root("/");
    for part in value.split('/').skip(1) {
        directory.push(part);
        ensure!(
            fs::symlink_metadata(&directory)?.file_type().is_dir(),
            "cache path contains a symlink or non-directory"
        );
    }
    Ok(directory)
}

pub fn clear(directory: &Path) -> Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            fs::remove_dir_all(entry.path())?;
        } else {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn archive_preserves_compiled_files_metadata_and_enforces_budget() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
        let root = std::env::temp_dir().join(format!("snapshotd-cache-{}", uuid::Uuid::new_v4()));
        let source = root.join("source");
        let destination = root.join("destination");
        fs::create_dir_all(source.join("empty")).unwrap();
        fs::create_dir_all(&destination).unwrap();
        fs::write(source.join("kernel.so"), b"compiled kernel").unwrap();
        fs::set_permissions(source.join("kernel.so"), fs::Permissions::from_mode(0o750)).unwrap();
        symlink("kernel.so", source.join("current.so")).unwrap();
        let _socket = std::os::unix::net::UnixListener::bind(source.join("worker.sock")).unwrap();
        let before = fs::metadata(source.join("kernel.so")).unwrap();
        let archive = root.join("cache.tar");
        capture(&source, &archive, 1 << 20).await.unwrap();
        restore(&archive, &destination).await.unwrap();
        let after = fs::metadata(destination.join("kernel.so")).unwrap();
        assert_eq!(
            fs::read(destination.join("kernel.so")).unwrap(),
            b"compiled kernel"
        );
        assert_eq!(
            (
                before.uid(),
                before.gid(),
                before.mode(),
                before.mtime(),
                before.mtime_nsec()
            ),
            (
                after.uid(),
                after.gid(),
                after.mode(),
                after.mtime(),
                after.mtime_nsec()
            )
        );
        assert_eq!(
            fs::read_link(destination.join("current.so")).unwrap(),
            Path::new("kernel.so")
        );
        assert!(destination.join("empty").is_dir());
        assert!(!destination.join("worker.sock").exists());
        assert!(
            capture(&source, &root.join("too-small.tar"), 8)
                .await
                .is_err()
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cache_requires_an_isolated_emptydir_mount() {
        let config = json!({"container":{"volumeMounts":[{"name":"jit","mountPath":"/var/cache/vllm"}]},"volumes":[{"name":"jit","emptyDir":{}}],"pod":{}});
        assert!(validate(&config, "/var/cache/vllm").is_ok());
        for bad in [
            "/",
            "relative",
            "/var/../cache",
            "/var//cache",
            "/dev/shm",
            "/run",
            "/var/cache/vllm/subdir",
        ] {
            assert!(validate(&config, bad).is_err(), "{bad}");
        }
        for (key, value) in [
            ("readOnly", json!(true)),
            ("subPath", json!("jit")),
            ("subPathExpr", json!("$(POD)")),
        ] {
            let mut changed = config.clone();
            changed["container"]["volumeMounts"][0][key] = value;
            assert!(validate(&changed, "/var/cache/vllm").is_err());
        }
        let mut external = config.clone();
        external["volumes"][0] =
            json!({"name":"jit","persistentVolumeClaim":{"claimName":"shared"}});
        assert!(validate(&external, "/var/cache/vllm").is_err());
        for mount in [
            json!({"name":"other","mountPath":"/var/cache/vllm/nested"}),
            json!({"name":"jit","mountPath":"/alias"}),
        ] {
            let mut changed = config.clone();
            changed["container"]["volumeMounts"]
                .as_array_mut()
                .unwrap()
                .push(mount);
            assert!(validate(&changed, "/var/cache/vllm").is_err());
        }
    }
}
