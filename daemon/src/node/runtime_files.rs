//! Preserve shared-memory and log metadata through encryption and transfer.
use std::fs;
use std::path::Path;

use anyhow::{Result, ensure};
use tokio::process::Command;

use super::{archive, cache, process};

pub async fn capture(root: &Path, output: &Path, budget: u64) -> Result<()> {
    let shm = root.join("dev/shm");
    ensure!(
        fs::symlink_metadata(&shm)?.is_dir(),
        "shared memory is not a directory"
    );
    cache::regular_tree(&shm)?;
    ensure!(
        fs::symlink_metadata(root.join("run/snapshotd/server.log"))?.is_file(),
        "server log is not a regular file"
    );
    let mut command = Command::new("tar");
    command
        .args(["--create", "--format=posix", "--file=-", "--directory"])
        .arg(root.join("dev"))
        .arg("shm")
        .arg("--directory")
        .arg(root.join("run/snapshotd"))
        .arg("server.log");
    archive::capture(command, output, budget).await
}

pub async fn restore(input: &Path, root: &Path) -> Result<()> {
    ensure!(input.is_file(), "checkpoint runtime archive is missing");
    for (directory, member) in [
        (root.join("dev"), "shm"),
        (root.join("run/snapshotd"), "server.log"),
    ] {
        let mut command = Command::new("tar");
        command.args([
            "--extract",
            "--same-owner",
            "--same-permissions",
            "--delay-directory-restore",
        ]);
        if member == "server.log" {
            // O_CREAT on another UID's existing file in a sticky directory is
            // denied by fs.protected_regular even for root. Replace the inode
            // before CRIU reopens it, preserving the captured owner and mode.
            command.arg("--unlink-first");
        }
        command
            .arg("--file")
            .arg(input)
            .arg("--directory")
            .arg(directory)
            .arg(member);
        process::run(&mut command, "restore runtime files").await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

    #[tokio::test]
    async fn runtime_archive_keeps_sticky_modes_owners_and_encrypted_contents() {
        let base = std::env::temp_dir().join(format!("snapshotd-runtime-{}", uuid::Uuid::new_v4()));
        let source = base.join("source");
        let destination = base.join("destination");
        let image = base.join("image");
        let plain = base.join("plain");
        for root in [&source, &destination] {
            fs::create_dir_all(root.join("dev/shm")).unwrap();
            fs::create_dir_all(root.join("run/snapshotd")).unwrap();
            for dir in ["dev/shm", "run/snapshotd"] {
                fs::set_permissions(root.join(dir), fs::Permissions::from_mode(0o1777)).unwrap();
            }
            fs::write(root.join("run/snapshotd/server.log"), b"server log\n").unwrap();
        }
        fs::create_dir_all(&image).unwrap();
        fs::write(source.join("dev/shm/region"), b"shared region").unwrap();
        fs::set_permissions(
            source.join("dev/shm/region"),
            fs::Permissions::from_mode(0o600),
        )
        .unwrap();
        fs::write(destination.join("dev/shm/region"), b"stale shared region").unwrap();
        fs::set_permissions(
            destination.join("dev/shm/region"),
            fs::Permissions::from_mode(0o600),
        )
        .unwrap();
        symlink("region", source.join("dev/shm/link")).unwrap();
        // Root CI exercises the protected_regular case with a different owner.
        if rustix::process::geteuid().is_root() {
            for path in [
                source.join("run/snapshotd/server.log"),
                destination.join("run/snapshotd/server.log"),
                source.join("dev/shm/region"),
                destination.join("dev/shm/region"),
            ] {
                std::os::unix::fs::chown(path, Some(2000), Some(2000)).unwrap();
            }
        }
        capture(&source, &image.join("runtime.tar"), 1 << 20)
            .await
            .unwrap();
        assert!(capture(&source, &base.join("small.tar"), 8).await.is_err());
        let key = crate::encrypt::StoreKey::ephemeral().unwrap();
        let captured = fs::read(image.join("runtime.tar")).unwrap();
        crate::encrypt::seal_dir(&image, &key).unwrap();
        assert_ne!(fs::read(image.join("runtime.tar")).unwrap(), captured);
        crate::encrypt::unseal_dir(&image, &plain, &key).unwrap();
        restore(&plain.join("runtime.tar"), &destination)
            .await
            .unwrap();
        for path in ["dev/shm", "dev/shm/region", "run/snapshotd/server.log"] {
            let before = fs::metadata(source.join(path)).unwrap();
            let after = fs::metadata(destination.join(path)).unwrap();
            assert_eq!(
                (before.uid(), before.gid(), before.mode()),
                (after.uid(), after.gid(), after.mode()),
                "{path}"
            );
        }
        assert_eq!(
            fs::read(destination.join("dev/shm/region")).unwrap(),
            b"shared region"
        );
        assert_eq!(
            fs::read(destination.join("run/snapshotd/server.log")).unwrap(),
            b"server log\n"
        );
        assert_eq!(
            fs::read_link(destination.join("dev/shm/link")).unwrap(),
            Path::new("region")
        );
        fs::remove_dir_all(base).unwrap();
    }
}
