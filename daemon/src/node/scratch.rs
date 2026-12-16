//! Private, per-restore plaintext storage, optionally on the node's data disk.
use std::fs;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use tracing::warn;

pub struct PlainDirectory(PathBuf);

impl PlainDirectory {
    /// The operator creates the parent; never reuse or remove a pre-existing child.
    pub fn create(parent: &Path) -> Result<Self> {
        ensure!(
            parent.is_absolute(),
            "restore scratch directory must be absolute"
        );
        let metadata = fs::symlink_metadata(parent).context("stat restore scratch directory")?;
        ensure!(
            metadata.is_dir(),
            "restore scratch parent must be a real directory"
        );
        ensure!(
            metadata.uid() == rustix::process::geteuid().as_raw()
                && metadata.permissions().mode() & 0o022 == 0,
            "restore scratch parent must be owned by the daemon and not writable by others"
        );
        let path = parent.join(format!("plain-{}", uuid::Uuid::new_v4()));
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .context("create private restore scratch directory")?;
        Ok(Self(path))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for PlainDirectory {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) {
            warn!(dir = %self.0.display(), %error, "could not remove decrypted restore staging directory");
        }
    }
}

/// Ciphertext is an upper bound for plaintext size. Fail on unreadable entries
/// rather than underestimating the space needed for a large restore.
pub fn image_bytes(dir: &Path) -> Result<u64> {
    let mut bytes = 0u64;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let size = if kind.is_dir() {
            image_bytes(&entry.path())?
        } else if kind.is_file() {
            entry.metadata()?.len()
        } else {
            anyhow::bail!(
                "non-regular entry in restore image: {}",
                entry.path().display()
            );
        };
        bytes = bytes
            .checked_add(size)
            .context("restore image size overflow")?;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::sync::Arc;

    #[test]
    fn private_unique_scratch_lives_until_the_last_worker_finishes() {
        let parent =
            std::env::temp_dir().join(format!("snapshotd-scratch-{}", uuid::Uuid::new_v4()));
        fs::DirBuilder::new().mode(0o700).create(&parent).unwrap();
        let first = Arc::new(PlainDirectory::create(&parent).unwrap());
        let second = PlainDirectory::create(&parent).unwrap();
        let path = first.path().to_path_buf();
        assert_ne!(path, second.path());
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o700
        );
        let worker = Arc::clone(&first);
        drop(first);
        fs::write(worker.path().join("pages"), b"plaintext").unwrap();
        assert!(path.exists());
        drop(worker);
        assert!(!path.exists());
        drop(second);
        assert_eq!(fs::read_dir(&parent).unwrap().count(), 0);
        fs::remove_dir(parent).unwrap();
    }

    #[test]
    fn refuses_unsafe_parent_and_unknown_image_size() {
        let parent =
            std::env::temp_dir().join(format!("snapshotd-scratch-{}", uuid::Uuid::new_v4()));
        fs::DirBuilder::new().mode(0o700).create(&parent).unwrap();
        fs::write(parent.join("pages"), b"abc").unwrap();
        assert_eq!(image_bytes(&parent).unwrap(), 3);
        symlink(parent.join("pages"), parent.join("alias")).unwrap();
        assert!(image_bytes(&parent).is_err());
        symlink(&parent, parent.join("parent-link")).unwrap();
        assert!(PlainDirectory::create(&parent.join("parent-link")).is_err());
        fs::set_permissions(&parent, fs::Permissions::from_mode(0o777)).unwrap();
        assert!(PlainDirectory::create(&parent).is_err());
        assert!(PlainDirectory::create(Path::new("relative")).is_err());
        fs::remove_dir_all(parent).unwrap();
    }
}
