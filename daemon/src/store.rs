//! A node's checkpoint stores. Each class of store is a directory, with one
//! directory per revision of each workload:
//!
//! ```text
//! <class>/<namespace>/<workload>/<hash>/image/           the checkpoint; it appears whole, by rename
//! <class>/<namespace>/<workload>/<hash>/incoming-<pod>/  a capture or a pull in progress
//! <class>/<namespace>/<workload>/<hash>/failed-<pod>     why this pod no longer tries
//! <class>/<namespace>/<workload>/<hash>/stale-<pod>/     an image taken in another environment, being removed
//! <class>/<namespace>/<workload>/<hash>/condemning-<pod>/ an image too many pods failed to restore, being removed
//! <class>/<namespace>/<workload>/<hash>/condemned/<id>/  what those pods recorded, and the end of CRIU's log
//! <class>/<namespace>/<workload>/<hash>/restores         one line per restore of the image since one last worked: which, by which pod, how it ended
//! <class>/<namespace>/<workload>/<hash>/restores.lock    held while `restores` is appended to or rewritten
//! <class>/<namespace>/<workload>/<hash>/recaptured       the environment the image was last recaptured for
//! <class>/<namespace>/<workload>/<hash>/abandoned        the environment no more captures are taken in
//! <class>/<namespace>/<workload>/<hash>/used             touched when a pod of the revision starts
//! ```
//!
//! `<workload>` names a role and a group member too when the pod has them; see
//! [`Workload`].
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::num::NonZeroUsize;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::node::environment::Environment;
use crate::node::manifest::{ImageId, Manifest};
use crate::node::step::Step;

pub const DEFAULT_CLASS: &str = "default";
const USED: &str = "used";
const RECAPTURED: &str = "recaptured";
const ABANDONED: &str = "abandoned";
const RESTORES: &str = "restores";
const RESTORES_LOCK: &str = "restores.lock";
const RESTORES_REWRITE: &str = "restores.new";
const CONDEMNED: &str = "condemned";
/// Bytes of CRIU's restore log kept with a condemned image.
pub const RESTORE_LOG_TAIL: usize = 4096;

/// Separates a workload's name from its role, and the role from the member.
/// Label values contain neither.
const ROLE_SEPARATOR: char = '@';
const MEMBER_SEPARATOR: char = '+';

/// Identifies a checkpoint's target workload, optional disaggregated role, and
/// optional multi-pod group member index (`name`, `name@role`, `name+member`,
/// or `name@role+member`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Workload {
    name: String,
    role: Option<String>,
    member: Option<u32>,
}

impl Workload {
    pub fn new(name: &str, role: Option<&str>, member: Option<u32>) -> Result<Self> {
        ensure!(valid_part(name), "{name:?} cannot name a workload");
        if let Some(role) = role {
            ensure!(valid_part(role), "{role:?} cannot name a role");
        }
        Ok(Self {
            name: name.to_string(),
            role: role.map(str::to_string),
            member,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Which pod of its group this is, when the group has more than one.
    pub fn member(&self) -> Option<u32> {
        self.member
    }
}

impl FromStr for Workload {
    type Err = anyhow::Error;

    fn from_str(component: &str) -> Result<Self> {
        let (rest, member) = match component.split_once(MEMBER_SEPARATOR) {
            Some((rest, member)) => {
                ensure!(
                    !member.is_empty() && member.chars().all(|c| c.is_ascii_digit()),
                    "{member:?} cannot name a member"
                );
                (rest, Some(member.parse().context("a member index")?))
            }
            None => (component, None),
        };
        let (name, role) = match rest.split_once(ROLE_SEPARATOR) {
            Some((name, role)) => (name, Some(role)),
            None => (rest, None),
        };
        Self::new(name, role, member)
    }
}

impl fmt::Display for Workload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)?;
        if let Some(role) = &self.role {
            write!(f, "{ROLE_SEPARATOR}{role}")?;
        }
        if let Some(member) = self.member {
            write!(f, "{MEMBER_SEPARATOR}{member}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RevisionKey {
    namespace: String,
    workload: Workload,
    hash: String,
}

impl RevisionKey {
    pub fn new(namespace: &str, workload: Workload, hash: &str) -> Result<Self> {
        for part in [namespace, hash] {
            ensure!(valid_part(part), "{part:?} cannot name part of a revision");
        }
        Ok(Self {
            namespace: namespace.to_string(),
            workload,
            hash: hash.to_string(),
        })
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    pub fn workload(&self) -> &Workload {
        &self.workload
    }

    fn dir(&self, store: &Path) -> PathBuf {
        store
            .join(&self.namespace)
            .join(self.workload.to_string())
            .join(&self.hash)
    }

    #[cfg(any(test, feature = "nixl"))]
    pub fn image_dir(&self, store: &Path) -> PathBuf {
        self.dir(store).join("image")
    }
}

fn valid_part(part: &str) -> bool {
    !part.is_empty()
        && !part.starts_with('.')
        && part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

impl FromStr for RevisionKey {
    type Err = anyhow::Error;

    fn from_str(name: &str) -> Result<Self> {
        let parts: Vec<&str> = name.split('/').collect();
        let [namespace, workload, hash] = parts[..] else {
            anyhow::bail!("{name:?} is not <namespace>/<workload>/<hash>");
        };
        Self::new(namespace, workload.parse()?, hash)
    }
}

impl fmt::Display for RevisionKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}/{}", self.namespace, self.workload, self.hash)
    }
}

/// Why a revision was evicted by LRU to reclaim space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EvictionReason {
    NamespaceQuota,
    StoreQuota,
    LowSpace,
}

/// One revision evicted by LRU, and the bytes it freed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Eviction {
    pub revision: RevisionKey,
    pub bytes: u64,
    pub reason: EvictionReason,
}

/// The controller a pod's workload is named after, as the API server
/// reports it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Owner {
    pub api_version: String,
    pub kind: String,
    pub name: String,
    pub uid: String,
}

impl fmt::Display for Owner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {} ({})", self.kind, self.name, self.uid)
    }
}

/// The pod that captured an image, kept in the image's manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attestation {
    #[serde(default)]
    pub fingerprint: Option<crate::node::fingerprint::Fingerprint>,
    pub namespace: String,
    pub pod: String,
    pub uid: String,
    pub service_account: String,
    /// `None` for a pod that no controller owns.
    pub owner: Option<Owner>,
    /// The revision the pod was keyed to.
    pub revision: String,
}

impl Attestation {
    /// Replicas may share only within the same namespace, complete revision,
    /// ServiceAccount and controller identity (including UID). Unowned pods
    /// must both be unowned; their ServiceAccount is the trust boundary.
    pub fn same_principal(&self, other: &Self) -> bool {
        self.namespace == other.namespace
            && self.revision == other.revision
            && self.service_account == other.service_account
            && match (&self.owner, &other.owner) {
                (Some(ours), Some(theirs)) => ours == theirs,
                (None, None) => self.service_account == other.service_account,
                _ => false,
            }
    }
}

/// Storage class configuration (directory, space limits, and retention).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Class {
    pub dir: PathBuf,
    /// GiB the directory must have free before a checkpoint is taken.
    #[serde(default)]
    pub min_free_gib: u64,
    /// Total GiB the store class may hold across all namespaces (`0` or `None` for unlimited).
    #[serde(default)]
    pub store_limit_gib: Option<u64>,
    /// GiB one namespace may hold here before its checkpoints are evicted or refused (`0` or `None` for unlimited).
    #[serde(default)]
    pub namespace_limit_gib: Option<u64>,
    /// Hours a revision is kept after a pod of it last started (`0` or `None` for unlimited).
    #[serde(default)]
    pub retain_hours: Option<u64>,
}

fn active_limit_bytes(gib: Option<u64>) -> Option<u64> {
    gib.filter(|&v| v > 0).map(|v| v.saturating_mul(1 << 30))
}

fn has_active_staging(revision_dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(revision_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with("incoming-"))
    })
}

fn remove_revision_dir(dir: &Path) -> Result<Option<u64>> {
    let active = activities()
        .lock()
        .map_err(|_| anyhow::anyhow!("active revision lock poisoned"))?;
    if active.contains_key(dir) || has_active_staging(dir) || !dir.exists() {
        return Ok(None);
    }
    let class = dir
        .ancestors()
        .nth(3)
        .context("revision has no class directory")?;
    let trash = class.join(format!(".evict-{}", uuid::Uuid::new_v4()));
    fs::rename(dir, &trash).with_context(|| format!("retire {}", dir.display()))?;
    drop(active);
    let bytes = directory_bytes(&trash);
    fs::remove_dir_all(&trash).with_context(|| format!("remove {}", trash.display()))?;
    for emptied in dir.ancestors().skip(1).take(2) {
        let _ = fs::remove_dir(emptied);
    }
    Ok(Some(bytes))
}

impl Class {
    /// Effective store limit in bytes, or `None` when unlimited.
    pub fn store_limit_bytes(&self) -> Option<u64> {
        active_limit_bytes(self.store_limit_gib)
    }

    /// Effective per-namespace limit in bytes, or `None` when unlimited.
    pub fn namespace_limit_bytes(&self) -> Option<u64> {
        active_limit_bytes(self.namespace_limit_gib)
    }

    /// Whether a checkpoint of `revision` may be taken now.
    pub fn room(&self, revision: &RevisionKey) -> Result<()> {
        ensure_room(&self.dir, self.min_free_gib.saturating_mul(1 << 30))?;
        if let Some(limit) = self.store_limit_bytes() {
            let held = directory_bytes(&self.dir);
            ensure!(
                held < limit,
                "store {} holds {held} bytes and may hold {} GiB",
                self.dir.display(),
                self.store_limit_gib.unwrap_or(0)
            );
        }
        if let Some(limit) = self.namespace_limit_bytes() {
            let held = directory_bytes(&self.dir.join(&revision.namespace));
            ensure!(
                held < limit,
                "namespace {} holds {held} bytes in {} and may hold {} GiB",
                revision.namespace,
                self.dir.display(),
                self.namespace_limit_gib.unwrap_or(0)
            );
        }
        Ok(())
    }

    /// Check room for a new checkpoint of `revision`, evicting LRU revisions if needed.
    pub fn make_room(&self, revision: &RevisionKey) -> Result<(Result<()>, Vec<Eviction>)> {
        if self.room(revision).is_ok() {
            return Ok((Ok(()), Vec::new()));
        }
        let evicted = self.evict_lru(Some(revision))?;
        Ok((self.room(revision), evicted))
    }

    /// Check whether an already-staged checkpoint of `revision` fits within the
    /// class's limits, evicting other LRU revisions if needed.
    pub fn check_publish(&self, revision: &RevisionKey) -> Result<(Result<()>, Vec<Eviction>)> {
        let within_limits = || -> Result<()> {
            ensure_room(&self.dir, self.min_free_gib.saturating_mul(1 << 30))?;
            if let Some(limit) = self.store_limit_bytes() {
                let held = directory_bytes(&self.dir);
                ensure!(
                    held <= limit,
                    "store {} holds {held} bytes after staging and may hold {} GiB",
                    self.dir.display(),
                    self.store_limit_gib.unwrap_or(0)
                );
            }
            if let Some(limit) = self.namespace_limit_bytes() {
                let held = directory_bytes(&self.dir.join(&revision.namespace));
                ensure!(
                    held <= limit,
                    "namespace {} holds {held} bytes in {} after staging and may hold {} GiB",
                    revision.namespace,
                    self.dir.display(),
                    self.namespace_limit_gib.unwrap_or(0)
                );
            }
            Ok(())
        };
        if within_limits().is_ok() {
            return Ok((Ok(()), Vec::new()));
        }
        let evicted = self.evict_lru(Some(revision))?;
        Ok((within_limits(), evicted))
    }

    /// Maximum additional bytes that may be written for `revision` right now
    /// without violating `min_free_gib`, `store_limit_gib`, or `namespace_limit_gib`.
    pub fn available_budget(&self, revision: &RevisionKey) -> Result<u64> {
        let mut budget =
            free_bytes(&self.dir)?.saturating_sub(self.min_free_gib.saturating_mul(1 << 30));
        if let Some(limit) = self.store_limit_bytes() {
            let held = directory_bytes(&self.dir);
            budget = budget.min(limit.saturating_sub(held));
        }
        if let Some(limit) = self.namespace_limit_bytes() {
            let held = directory_bytes(&self.dir.join(&revision.namespace));
            budget = budget.min(limit.saturating_sub(held));
        }
        Ok(budget)
    }

    /// Evict least-recently-used revisions until namespace quota, store quota,
    /// and minimum free space are satisfied (or no evictable revisions remain).
    /// Revisions with active `incoming-*` staging directories and `protect` are skipped.
    pub fn evict_lru(&self, protect: Option<&RevisionKey>) -> Result<Vec<Eviction>> {
        let mut candidates: Vec<(SystemTime, RevisionKey, PathBuf, u64)> = Vec::new();
        for (revision, dir) in revisions(&self.dir) {
            if protect.is_some_and(|p| p == &revision) || has_active_staging(&dir) {
                continue;
            }
            let used = last_used(&dir).unwrap_or(SystemTime::UNIX_EPOCH);
            let bytes = directory_bytes(&dir);
            candidates.push((used, revision, dir, bytes));
        }
        candidates.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.to_string().cmp(&b.1.to_string()))
        });

        let mut evicted = Vec::new();
        let mut alive = vec![true; candidates.len()];

        // 1. Per-namespace quota eviction.
        if let Some(ns_limit) = self.namespace_limit_bytes() {
            let mut ns_held: BTreeMap<String, u64> = BTreeMap::new();
            for (revision, dir) in revisions(&self.dir) {
                *ns_held.entry(revision.namespace).or_default() += directory_bytes(&dir);
            }
            for (idx, (_, revision, dir, _)) in candidates.iter().enumerate() {
                let ns = &revision.namespace;
                let strict = protect.is_some_and(|p| p.namespace() == ns);
                let held = ns_held.get(ns).copied().unwrap_or(0);
                let over = if strict {
                    held >= ns_limit
                } else {
                    held > ns_limit
                };
                if !over {
                    continue;
                }
                let Some(freed) = remove_revision_dir(dir)? else {
                    continue;
                };
                alive[idx] = false;
                if let Some(entry) = ns_held.get_mut(ns) {
                    *entry = entry.saturating_sub(freed);
                }
                evicted.push(Eviction {
                    revision: revision.clone(),
                    bytes: freed,
                    reason: EvictionReason::NamespaceQuota,
                });
            }
        }

        // 2. Store-wide quota eviction.
        if let Some(store_limit) = self.store_limit_bytes() {
            let mut total = directory_bytes(&self.dir);
            let strict = protect.is_some();
            for (idx, (_, revision, dir, _)) in candidates.iter().enumerate() {
                if !alive[idx] {
                    continue;
                }
                let over = if strict {
                    total >= store_limit
                } else {
                    total > store_limit
                };
                if !over {
                    break;
                }
                let Some(freed) = remove_revision_dir(dir)? else {
                    continue;
                };
                alive[idx] = false;
                total = total.saturating_sub(freed);
                evicted.push(Eviction {
                    revision: revision.clone(),
                    bytes: freed,
                    reason: EvictionReason::StoreQuota,
                });
            }
        }

        // 3. Low filesystem free-space eviction.
        let min_free = self.min_free_gib.saturating_mul(1 << 30);
        if min_free > 0 {
            for (idx, (_, revision, dir, _)) in candidates.iter().enumerate() {
                if !alive[idx] {
                    continue;
                }
                if free_bytes(&self.dir)? >= min_free {
                    break;
                }
                let Some(freed) = remove_revision_dir(dir)? else {
                    continue;
                };
                alive[idx] = false;
                evicted.push(Eviction {
                    revision: revision.clone(),
                    bytes: freed,
                    reason: EvictionReason::LowSpace,
                });
            }
        }

        Ok(evicted)
    }

    pub fn usage(&self) -> Vec<Usage> {
        let mut held: BTreeMap<(String, String), (u64, u64)> = BTreeMap::new();
        for (revision, dir) in revisions(&self.dir) {
            let (bytes, count) = held
                .entry((revision.namespace, revision.workload.to_string()))
                .or_default();
            *bytes += directory_bytes(&dir);
            *count += 1;
        }
        held.into_iter()
            .map(|((namespace, workload), (bytes, revisions))| Usage {
                namespace,
                workload,
                bytes,
                revisions,
            })
            .collect()
    }

    pub fn free_bytes(&self) -> Result<u64> {
        free_bytes(&self.dir)
    }

    /// Returns the revisions it removed and the bytes each held.
    pub fn sweep(&self, now: SystemTime) -> Result<Vec<(RevisionKey, u64)>> {
        let Some(hours) = self.retain_hours.filter(|&h| h > 0) else {
            return Ok(Vec::new());
        };
        let kept = Duration::from_secs(hours.saturating_mul(3600));
        let mut removed = Vec::new();
        for (revision, dir) in revisions(&self.dir) {
            if has_active_staging(&dir) {
                continue;
            }
            if now.duration_since(last_used(&dir)?).unwrap_or_default() <= kept {
                continue;
            }
            let active = activities()
                .lock()
                .map_err(|_| anyhow::anyhow!("active revision lock poisoned"))?;
            if active.contains_key(&dir)
                || now.duration_since(last_used(&dir)?).unwrap_or_default() <= kept
            {
                continue;
            }
            let trash = self.dir.join(format!(".evict-{}", uuid::Uuid::new_v4()));
            fs::rename(&dir, &trash).with_context(|| format!("retire {}", dir.display()))?;
            drop(active);
            let bytes = directory_bytes(&trash);
            fs::remove_dir_all(&trash).with_context(|| format!("remove {}", trash.display()))?;
            for emptied in dir.ancestors().skip(1).take(2) {
                let _ = fs::remove_dir(emptied);
            }
            removed.push((revision, bytes));
        }
        Ok(removed)
    }
}

/// What one workload's revisions hold in a class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Usage {
    pub namespace: String,
    pub workload: String,
    pub bytes: u64,
    pub revisions: u64,
}

fn subdirectories(dir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter_map(|entry| Some((entry.file_name().into_string().ok()?, entry.path())))
        .collect()
}

fn revisions(store: &Path) -> Vec<(RevisionKey, PathBuf)> {
    let mut found = Vec::new();
    for (namespace, dir) in subdirectories(store) {
        for (workload, dir) in subdirectories(&dir) {
            for (hash, dir) in subdirectories(&dir) {
                if let Ok(revision) =
                    format!("{namespace}/{workload}/{hash}").parse::<RevisionKey>()
                {
                    found.push((revision, dir));
                }
            }
        }
    }
    found
}

fn last_used(revision_dir: &Path) -> Result<SystemTime> {
    let marker = revision_dir.join(USED);
    let dated = if marker.exists() {
        marker.as_path()
    } else {
        revision_dir
    };
    fs::metadata(dated)
        .and_then(|metadata| metadata.modified())
        .with_context(|| format!("read when {} was last used", dated.display()))
}

/// The classes of store a daemon offers, by name. One is always `default`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Classes(BTreeMap<String, Class>);

impl fmt::Display for Classes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let named: Vec<String> = self
            .iter()
            .map(|(name, class)| format!("{name}={}", class.dir.display()))
            .collect();
        f.write_str(&named.join(","))
    }
}

impl Classes {
    /// `default`, and the classes of the JSON object in `file` if one is given.
    pub fn load(default: Class, file: Option<&Path>) -> Result<Self> {
        let mut classes = match file {
            Some(file) => {
                let text =
                    fs::read_to_string(file).with_context(|| format!("read {}", file.display()))?;
                serde_json::from_str::<BTreeMap<String, Class>>(&text)
                    .with_context(|| format!("parse {}", file.display()))?
            }
            None => BTreeMap::new(),
        };
        ensure!(
            !classes.contains_key(DEFAULT_CLASS),
            "the class {DEFAULT_CLASS:?} is set by the daemon's own options"
        );
        classes.insert(DEFAULT_CLASS.to_string(), default);
        for (name, class) in &classes {
            fs::create_dir_all(&class.dir)
                .with_context(|| format!("create {} for class {name}", class.dir.display()))?;
        }
        let mut roots = Vec::<PathBuf>::new();
        for class in classes.values_mut() {
            class.dir = fs::canonicalize(&class.dir)?;
            ensure!(
                !roots
                    .iter()
                    .any(|root| class.dir.starts_with(root) || root.starts_with(&class.dir)),
                "store classes must not overlap"
            );
            fs::set_permissions(&class.dir, fs::Permissions::from_mode(0o700))?;
            roots.push(class.dir.clone());
        }
        Ok(Self(classes))
    }

    /// One daemon may manage a store at a time. Hold these locks until exit.
    pub fn lock(&self) -> Result<Vec<File>> {
        self.0
            .values()
            .map(|class| {
                let file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .mode(0o600)
                    .open(class.dir.join(".node.lock"))?;
                rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive)
                    .with_context(|| format!("another daemon is using {}", class.dir.display()))?;
                Ok(file)
            })
            .collect()
    }

    /// Called only after locking the stores and before starting any workload or peer work.
    pub fn clean_interrupted(&self) -> Result<()> {
        for class in self.0.values() {
            for (name, path) in subdirectories(&class.dir) {
                if name
                    .strip_prefix(".evict-")
                    .is_some_and(|id| uuid::Uuid::parse_str(id).is_ok())
                {
                    remove_tree(&path)?;
                }
            }
            for (_, dir) in revisions(&class.dir) {
                for (name, path) in subdirectories(&dir) {
                    if ["incoming-", "stale-", "condemning-"]
                        .iter()
                        .any(|prefix| name.strip_prefix(prefix).is_some_and(valid_part))
                    {
                        remove_tree(&path)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The class a pod named, or the default when it named none.
    pub fn get(&self, name: Option<&str>) -> Result<&Class> {
        let name = name.unwrap_or(DEFAULT_CLASS);
        match self.0.get(name) {
            Some(class) => Ok(class),
            None => bail!("this node has no store class {name:?}"),
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Class)> {
        self.0.iter().map(|(name, class)| (name.as_str(), class))
    }

    /// Return the image directory for `revision` from the first store class that holds it.
    #[cfg(any(test, feature = "nixl"))]
    pub fn image_of(&self, revision: &RevisionKey) -> Option<PathBuf> {
        self.0
            .values()
            .map(|class| revision.image_dir(&class.dir))
            .find(|image| image.is_dir())
    }
}

/// Return whether `dir` resides on a RAM-backed filesystem (`tmpfs` or `ramfs`),
/// where `O_DIRECT` fails with `EINVAL`, `fsync` is unnecessary, and parallel
/// `MAP_SHARED` writes bypass the VFS inode lock.
#[cfg(any(test, feature = "nixl"))]
pub fn is_ram_backed(dir: &Path) -> bool {
    const TMPFS_MAGIC: i64 = 0x0102_1994;
    const RAMFS_MAGIC: i64 = 0x8584_58f6;
    rustix::fs::statfs(dir).is_ok_and(|stat| matches!(stat.f_type, TMPFS_MAGIC | RAMFS_MAGIC))
}

fn free_bytes(dir: &Path) -> Result<u64> {
    let stat = rustix::fs::statvfs(dir).with_context(|| format!("stat {}", dir.display()))?;
    Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
}

pub fn ensure_room(dir: &Path, bytes: u64) -> Result<()> {
    let free = free_bytes(dir)?;
    ensure!(
        free >= bytes,
        "{} has {free} bytes free and needs {bytes}",
        dir.display()
    );
    Ok(())
}

/// Recursively sum regular-file sizes under `dir`, ignoring unreadable entries.
pub fn directory_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => directory_bytes(&entry.path()),
            Ok(kind) if kind.is_file() => entry.metadata().map_or(0, |metadata| metadata.len()),
            _ => 0,
        })
        .sum()
}

fn remove_tree(dir: &Path) -> Result<()> {
    match fs::remove_dir_all(dir) {
        Err(error) if error.kind() != ErrorKind::NotFound => {
            Err(error).with_context(|| format!("remove {}", dir.display()))
        }
        _ => Ok(()),
    }
}

/// How many pods must fail to restore an image in a row, with no restore
/// of it working in between, before it is condemned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CondemnAfter(NonZeroUsize);

impl CondemnAfter {
    pub fn reached_by(self, pods: usize) -> bool {
        pods >= self.0.get()
    }
}

impl FromStr for CondemnAfter {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        text.parse()
            .map(Self)
            .with_context(|| format!("{text:?} is not a pod count of at least 1"))
    }
}

impl fmt::Display for CondemnAfter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// One restore of an image into a pod.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attempt {
    pub image: ImageId,
    pub pod: String,
    #[serde(flatten)]
    pub outcome: Outcome,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum Outcome {
    Restored,
    /// `step` is `None` when the restore failed outside a step.
    Failed {
        step: Option<Step>,
        error: String,
    },
}

/// The pods that failed to restore `image` in a step that implicates it,
/// since a restore of it last worked.
fn failing_pods<'a>(attempts: &'a [Attempt], image: &ImageId) -> BTreeSet<&'a str> {
    let mut failing = BTreeSet::new();
    for attempt in attempts.iter().filter(|attempt| attempt.image == *image) {
        match &attempt.outcome {
            Outcome::Restored => failing.clear(),
            Outcome::Failed {
                step: Some(step), ..
            } if step.implicates_image() => {
                failing.insert(attempt.pod.as_str());
            }
            Outcome::Failed { .. } => {}
        }
    }
    failing
}

fn json_lines(attempts: &[&Attempt]) -> Result<Vec<u8>> {
    let mut lines = Vec::new();
    for attempt in attempts {
        serde_json::to_writer(&mut lines, attempt)?;
        lines.push(b'\n');
    }
    Ok(lines)
}

fn activities() -> &'static Mutex<BTreeMap<PathBuf, usize>> {
    static ACTIVE: OnceLock<Mutex<BTreeMap<PathBuf, usize>>> = OnceLock::new();
    ACTIVE.get_or_init(Mutex::default)
}

/// Keeps retention from deleting a checkpoint during capture, restore or transfer.
pub struct ActiveRevision(PathBuf);
impl ActiveRevision {
    pub fn pin(dir: &Path) -> Result<Self> {
        *activities()
            .lock()
            .map_err(|_| anyhow::anyhow!("active revision lock poisoned"))?
            .entry(dir.to_path_buf())
            .or_default() += 1;
        Ok(Self(dir.to_path_buf()))
    }
}
impl Drop for ActiveRevision {
    fn drop(&mut self) {
        if let Ok(mut active) = activities().lock()
            && let Some(count) = active.get_mut(&self.0)
        {
            *count -= 1;
            if *count == 0 {
                active.remove(&self.0);
            }
        }
    }
}

pub struct RevisionStore {
    _active: ActiveRevision,
    dir: PathBuf,
    revision: RevisionKey,
    pod: String,
    staging: PathBuf,
    failure: PathBuf,
    stale: PathBuf,
    condemning: PathBuf,
}

impl RevisionStore {
    /// Opening a revision for a pod counts as using it.
    pub fn open(store: &Path, revision: &RevisionKey, pod_uid: &str) -> Result<Self> {
        ensure!(
            valid_part(pod_uid),
            "pod UID must be one path component: {pod_uid:?}"
        );
        let dir = revision.dir(store);
        let active = ActiveRevision::pin(&dir)?;
        fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
        File::create(dir.join(USED))
            .and_then(|used| used.set_modified(SystemTime::now()))
            .with_context(|| format!("mark {} used", dir.display()))?;
        Ok(Self {
            _active: active,
            staging: dir.join(format!("incoming-{pod_uid}")),
            failure: dir.join(format!("failed-{pod_uid}")),
            stale: dir.join(format!("stale-{pod_uid}")),
            condemning: dir.join(format!("condemning-{pod_uid}")),
            pod: pod_uid.to_string(),
            revision: revision.clone(),
            dir,
        })
    }

    pub fn revision(&self) -> &RevisionKey {
        &self.revision
    }

    pub fn image_dir(&self) -> PathBuf {
        self.dir.join("image")
    }

    pub fn image_ready(&self) -> bool {
        self.image_dir().is_dir()
    }

    pub fn staging_dir(&self) -> &Path {
        &self.staging
    }

    pub fn clear_staging(&self) -> Result<()> {
        remove_tree(&self.staging).context("remove the unfinished image")
    }

    /// Take the image out of use by one rename, then delete it. An image
    /// another pod retired first leaves nothing to do.
    pub fn retire_image(&self) -> Result<()> {
        remove_tree(&self.stale)?;
        match fs::rename(self.image_dir(), &self.stale) {
            Ok(()) => remove_tree(&self.stale).context("remove the stale image"),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error).context("move the stale image aside"),
        }
    }

    fn environment_in(&self, marker: &str) -> Result<Option<Environment>> {
        let path = self.dir.join(marker);
        match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .with_context(|| format!("parse {}", path.display())),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
        }
    }

    fn mark(&self, marker: &str, environment: &Environment) -> Result<()> {
        let path = self.dir.join(marker);
        fs::write(&path, serde_json::to_vec_pretty(environment)?)
            .with_context(|| format!("write {}", path.display()))
    }

    /// The environment the image was last recaptured for, if it was.
    pub fn recaptured_for(&self) -> Result<Option<Environment>> {
        self.environment_in(RECAPTURED)
    }

    pub fn record_recapture(&self, environment: &Environment) -> Result<()> {
        self.mark(RECAPTURED, environment)
    }

    /// The environment in which captures of the revision stopped, if they did.
    pub fn abandoned_for(&self) -> Result<Option<Environment>> {
        self.environment_in(ABANDONED)
    }

    pub fn record_abandon(&self, environment: &Environment) -> Result<()> {
        self.mark(ABANDONED, environment)
    }

    /// Run `work` holding the revision's lock on `restores`, so no append
    /// lands in a file a rewrite is about to replace.
    fn locked_restores<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let path = self.dir.join(RESTORES_LOCK);
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .with_context(|| format!("open {}", path.display()))?;
        rustix::fs::flock(&lock, rustix::fs::FlockOperation::LockExclusive)
            .with_context(|| format!("lock {}", path.display()))?;
        work()
    }

    fn append(&self, attempt: &Attempt) -> Result<()> {
        let path = self.dir.join(RESTORES);
        let line = json_lines(&[attempt])?;
        File::options()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut restores| restores.write_all(&line))
            .with_context(|| format!("append to {}", path.display()))
    }

    /// Replace `restores` with `attempts` by one rename of a synced file.
    fn rewrite(&self, attempts: &[&Attempt]) -> Result<()> {
        let (path, new) = (self.dir.join(RESTORES), self.dir.join(RESTORES_REWRITE));
        let mut file = File::create(&new).with_context(|| format!("create {}", new.display()))?;
        file.write_all(&json_lines(attempts)?)
            .and_then(|()| file.sync_all())
            .with_context(|| format!("write {}", new.display()))?;
        fs::rename(&new, &path).with_context(|| format!("replace {}", path.display()))?;
        File::open(&self.dir)
            .and_then(|dir| dir.sync_all())
            .with_context(|| format!("sync {}", self.dir.display()))
    }

    fn read_attempts(&self) -> Result<Vec<Attempt>> {
        let path = self.dir.join(RESTORES);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
        };
        Ok(text
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect())
    }

    /// A restore that works makes every earlier attempt moot, so the log is
    /// cut down to it.
    pub fn record_restored(&self, image: ImageId) -> Result<()> {
        let restored = Attempt {
            image,
            pod: self.pod.clone(),
            outcome: Outcome::Restored,
        };
        self.locked_restores(|| self.rewrite(&[&restored]))
    }

    pub fn record_restore_failure(
        &self,
        image: ImageId,
        step: Option<Step>,
        error: &anyhow::Error,
    ) -> Result<()> {
        let failed = Attempt {
            image,
            pod: self.pod.clone(),
            outcome: Outcome::Failed {
                step,
                error: format!("{error:#}"),
            },
        };
        self.locked_restores(|| self.append(&failed))
    }

    /// Every restore recorded, oldest first. A line that does not parse,
    /// such as one cut short, is skipped.
    pub fn attempts(&self) -> Result<Vec<Attempt>> {
        self.locked_restores(|| self.read_attempts())
    }

    /// How many pods failed to restore `image` in a row, counting each pod
    /// once and only failures in steps that implicate the image.
    pub fn failing_pods(&self, image: &ImageId) -> Result<usize> {
        Ok(failing_pods(&self.attempts()?, image).len())
    }

    /// Take `image` out of use by one rename, if it is still the
    /// revision's image, then delete it. What its restores recorded, its
    /// manifest and the end of `restore_log` are kept under `condemned/`.
    /// Returns whether this call removed it.
    pub fn condemn(&self, image: &ImageId, restore_log: &[u8]) -> Result<bool> {
        match Manifest::load(&self.image_dir()) {
            Ok(manifest) if manifest.image.as_ref() == Some(image) => {}
            Ok(_) => return Ok(false),
            Err(_) if !self.image_ready() => return Ok(false),
            Err(error) => return Err(error),
        }
        remove_tree(&self.condemning)?;
        match fs::rename(self.image_dir(), &self.condemning) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error).context("move the condemned image aside"),
        }
        let kept = self.locked_restores(|| {
            let attempts = self.read_attempts()?;
            let (of_image, others): (Vec<&Attempt>, Vec<&Attempt>) =
                attempts.iter().partition(|attempt| attempt.image == *image);
            self.keep_evidence(image, &of_image, restore_log)?;
            self.rewrite(&others)
        });
        remove_tree(&self.condemning).context("remove the condemned image")?;
        kept?;
        Ok(true)
    }

    fn keep_evidence(
        &self,
        image: &ImageId,
        of_image: &[&Attempt],
        restore_log: &[u8],
    ) -> Result<()> {
        let evidence = self.dir.join(CONDEMNED).join(image.to_string());
        fs::create_dir_all(&evidence).with_context(|| format!("create {}", evidence.display()))?;
        fs::write(evidence.join(RESTORES), json_lines(of_image)?)
            .context("keep the condemned image's restores")?;
        let tail = &restore_log[restore_log.len().saturating_sub(RESTORE_LOG_TAIL)..];
        fs::write(evidence.join("restore.log"), tail).context("keep CRIU's restore log")?;
        fs::copy(Manifest::path(&self.condemning), Manifest::path(&evidence))
            .context("keep the condemned image's manifest")?;
        Ok(())
    }

    /// The images of the revision condemned on this node.
    #[cfg(any(test, feature = "nixl"))]
    pub fn condemned(&self) -> Result<BTreeSet<ImageId>> {
        let dir = self.dir.join(CONDEMNED);
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(BTreeSet::new()),
            Err(error) => return Err(error).with_context(|| format!("read {}", dir.display())),
        };
        Ok(entries
            .flatten()
            .filter_map(|entry| entry.file_name().to_str()?.parse().ok())
            .collect())
    }

    /// Publish a checkpoint pulled into staging, unless this node condemned
    /// it or cannot restore it, in which case it is dropped and the reason
    /// returned.
    #[cfg(any(test, feature = "nixl"))]
    pub fn publish_pulled(
        &self,
        node: &Environment,
        condemned: &BTreeSet<ImageId>,
    ) -> Result<Option<String>> {
        let refusal = match Manifest::load(&self.staging) {
            Ok(manifest) => manifest.pull_refusal(node, condemned),
            Err(error) => Some(format!("{error:#}")),
        };
        match refusal {
            None => self.publish().map(|()| None),
            Some(reason) => self.clear_staging().map(|()| Some(reason)),
        }
    }

    /// If another pod published first, that image stays and this one is dropped.
    pub fn publish(&self) -> Result<()> {
        match fs::rename(&self.staging, self.image_dir()) {
            Ok(()) => Ok(()),
            Err(_) if self.image_ready() => self.clear_staging(),
            Err(error) => Err(error).context("publish the image"),
        }
    }

    pub fn failed_before(&self) -> bool {
        self.failure.exists()
    }

    pub fn record_failure(&self, error: &anyhow::Error) -> Result<()> {
        fs::write(&self.failure, format!("{error:#}\n")).context("record the failure")
    }
}

/// Reservations count the full upper bound until publication. Counting bytes
/// already written twice is conservative and prevents concurrent oversubscription.
#[derive(Default)]
pub struct Budgets(Mutex<Vec<Reserved>>);
struct Reserved {
    id: u64,
    dir: PathBuf,
    namespace: String,
    bytes: u64,
    device: u64,
}

pub struct Reservation {
    budgets: Arc<Budgets>,
    id: u64,
    class: Class,
    namespace: String,
    bytes: u64,
}

impl Budgets {
    pub fn reserve(
        self: &Arc<Self>,
        class: &Class,
        revision: &RevisionKey,
        bytes: u64,
    ) -> Result<Arc<Reservation>> {
        ensure!(bytes > 0, "checkpoint reservation must be positive");
        let device = fs::metadata(&class.dir)?.dev();
        let mut held = self
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("storage budget lock poisoned"))?;
        let sum = |same_namespace: bool| -> Result<u64> {
            held.iter()
                .filter(|entry| {
                    if same_namespace {
                        entry.dir == class.dir && entry.namespace == revision.namespace()
                    } else {
                        entry.device == device
                    }
                })
                .try_fold(0u64, |sum, entry| {
                    sum.checked_add(entry.bytes).context("reservation overflow")
                })
        };
        let floor = class
            .min_free_gib
            .checked_mul(1 << 30)
            .context("free-space limit overflow")?;
        let needed = sum(false)?
            .checked_add(bytes)
            .and_then(|n| n.checked_add(floor))
            .context("reservation overflow")?;
        ensure_room(&class.dir, needed)?;
        if let Some(limit) = class.namespace_limit_bytes() {
            let used = directory_bytes(&class.dir.join(revision.namespace()));
            let total = used
                .checked_add(sum(true)?)
                .and_then(|n| n.checked_add(bytes))
                .context("namespace usage overflow")?;
            ensure!(
                total <= limit,
                "namespace {} cannot reserve {bytes} bytes: usage and reservations would exceed {limit}",
                revision.namespace()
            );
        }
        if let Some(limit) = class.store_limit_bytes() {
            let reserved = held
                .iter()
                .filter(|entry| entry.dir == class.dir)
                .try_fold(0u64, |sum, entry| {
                    sum.checked_add(entry.bytes).context("reservation overflow")
                })?;
            let total = directory_bytes(&class.dir)
                .checked_add(reserved)
                .and_then(|n| n.checked_add(bytes))
                .context("store usage overflow")?;
            ensure!(
                total <= limit,
                "store cannot reserve {bytes} bytes: usage and reservations would exceed {limit}"
            );
        }
        let id = held
            .iter()
            .map(|entry| entry.id)
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .context("reservation ID overflow")?;
        held.push(Reserved {
            id,
            dir: class.dir.clone(),
            namespace: revision.namespace().to_string(),
            bytes,
            device,
        });
        Ok(Arc::new(Reservation {
            budgets: Arc::clone(self),
            id,
            class: class.clone(),
            namespace: revision.namespace().to_string(),
            bytes,
        }))
    }
}

impl Reservation {
    #[cfg(feature = "nixl")]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn check(&self, staging: &Path) -> Result<()> {
        let written = directory_bytes(staging);
        ensure!(
            written <= self.bytes,
            "checkpoint grew to {written} bytes beyond its {} byte reservation",
            self.bytes
        );
        ensure_room(
            &self.class.dir,
            self.class.min_free_gib.saturating_mul(1 << 30),
        )?;
        if let Some(limit) = self.class.namespace_limit_bytes() {
            ensure!(
                directory_bytes(&self.class.dir.join(&self.namespace)) <= limit,
                "namespace storage budget exceeded"
            );
        }
        if let Some(limit) = self.class.store_limit_bytes() {
            ensure!(
                directory_bytes(&self.class.dir) <= limit,
                "store storage budget exceeded"
            );
        }
        Ok(())
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if let Ok(mut held) = self.budgets.0.lock() {
            held.retain(|entry| entry.id != self.id);
        }
    }
}

/// Poll external writers as well as validating the result before publication.
/// Filesystem quotas are still needed to prevent bursts between these checks.
pub async fn within_budget<T>(
    reservation: &Reservation,
    staging: &Path,
    work: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    tokio::pin!(work);
    let mut check = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            result = &mut work => {
                let result = result?;
                reservation.check(staging)?;
                return Ok(result);
            }
            _ = check.tick() => reservation.check(staging)?,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::{Duration, SystemTime};

    use anyhow::anyhow;

    use crate::node::environment::tests::{environment, with_driver};
    use crate::node::manifest::{ImageId, Manifest};
    use crate::node::step::Step;
    use crate::store::{
        Attempt, Class, Classes, CondemnAfter, EvictionReason, Outcome, RESTORE_LOG_TAIL,
        RevisionKey, RevisionStore, USED, Usage, Workload, directory_bytes, ensure_room,
        failing_pods, revisions,
    };

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("snapshotd-store-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn class(dir: &Path) -> Class {
        Class {
            dir: dir.to_path_buf(),
            min_free_gib: 0,
            store_limit_gib: None,
            namespace_limit_gib: None,
            retain_hours: None,
        }
    }

    fn revision(name: &str) -> RevisionKey {
        name.parse().unwrap()
    }

    /// A revision with an image of `bytes`, last used `idle_hours` ago.
    fn held(store: &Path, name: &str, bytes: usize, idle_hours: u64) -> PathBuf {
        let key = revision(name);
        let opened = RevisionStore::open(store, &key, "pod").unwrap();
        fs::create_dir_all(opened.image_dir()).unwrap();
        fs::write(opened.image_dir().join("pages-1.img"), vec![0; bytes]).unwrap();
        let used = SystemTime::now() - Duration::from_secs(idle_hours * 3600);
        File::options()
            .write(true)
            .open(key.dir(store).join(USED))
            .unwrap()
            .set_modified(used)
            .unwrap();
        key.dir(store)
    }

    #[test]
    fn lru_keeps_active_restore_and_transfer_revisions() {
        let dir = scratch("lru-active");
        let limited = Class {
            store_limit_gib: Some(1),
            ..class(&dir)
        };
        let image = held(&dir, "serving/qwen/aaa", 16, 10);
        File::create(image.join("image/pages-2.img"))
            .unwrap()
            .set_len(2 << 30)
            .unwrap();
        let active = super::ActiveRevision::pin(&image).unwrap();
        assert!(limited.evict_lru(None).unwrap().is_empty());
        assert!(image.exists());
        drop(active);
        assert_eq!(limited.evict_lru(None).unwrap().len(), 1);
        assert!(!image.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reservations_share_the_store_quota_across_namespaces() {
        let dir = scratch("reserve-store");
        fs::create_dir_all(&dir).unwrap();
        let limited = Class {
            store_limit_gib: Some(1),
            ..class(&dir)
        };
        let budgets = Arc::new(super::Budgets::default());
        let first = budgets
            .reserve(&limited, &revision("one/qwen/aaa"), 600 << 20)
            .unwrap();
        assert!(
            budgets
                .reserve(&limited, &revision("two/qwen/bbb"), 600 << 20)
                .is_err()
        );
        drop(first);
        assert!(
            budgets
                .reserve(&limited, &revision("two/qwen/bbb"), 600 << 20)
                .is_ok()
        );
        let unlimited = Class {
            namespace_limit_gib: Some(0),
            store_limit_gib: Some(0),
            ..class(&dir)
        };
        assert!(
            budgets
                .reserve(&unlimited, &revision("two/qwen/bbb"), 1)
                .is_ok()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_pod_gets_the_class_it_names_and_the_default_when_it_names_none() {
        let dir = scratch("classes");
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("classes.json");
        let shared = dir.join("shared");
        fs::write(
            &file,
            format!(
                r#"{{"shared": {{"dir": "{}", "namespace_limit_gib": 500, "retain_hours": 24}}}}"#,
                shared.display()
            ),
        )
        .unwrap();
        let classes = Classes::load(class(&dir.join("local")), Some(&file)).unwrap();
        assert_eq!(classes.get(None).unwrap().dir, dir.join("local"));
        assert_eq!(
            classes.get(Some("shared")).unwrap(),
            &Class {
                dir: shared.clone(),
                min_free_gib: 0,
                store_limit_gib: None,
                namespace_limit_gib: Some(500),
                retain_hours: Some(24),
            }
        );
        assert!(shared.is_dir() && dir.join("local").is_dir());
        assert!(classes.get(Some("fast")).is_err());
        assert_eq!(
            classes.to_string(),
            format!(
                "default={},shared={}",
                dir.join("local").display(),
                shared.display()
            )
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_classes_file_cannot_redefine_default_or_carry_unknown_fields() {
        let dir = scratch("bad-classes");
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("classes.json");
        for text in [
            r#"{"default": {"dir": "/elsewhere"}}"#,
            r#"{"shared": {"dir": "/shared", "retain_days": 1}}"#,
            r#"{"shared": {"min_free_gib": 1}}"#,
            "not json",
        ] {
            fs::write(&file, text).unwrap();
            assert!(Classes::load(class(&dir), Some(&file)).is_err(), "{text}");
        }
        assert!(Classes::load(class(&dir), Some(&dir.join("missing.json"))).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_image_is_found_in_whichever_class_holds_it() {
        let dir = scratch("image-of");
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("classes.json");
        fs::write(
            &file,
            format!(
                r#"{{"shared": {{"dir": "{}"}}}}"#,
                dir.join("shared").display()
            ),
        )
        .unwrap();
        let classes = Classes::load(class(&dir.join("local")), Some(&file)).unwrap();
        held(&dir.join("shared"), "serving/qwen/aaa", 10, 0);
        let opened = RevisionStore::open(&dir.join("local"), &revision("serving/qwen/bbb"), "pod");
        assert!(opened.is_ok());
        assert_eq!(
            classes.image_of(&revision("serving/qwen/aaa")),
            Some(dir.join("shared/serving/qwen/aaa/image"))
        );
        assert_eq!(classes.image_of(&revision("serving/qwen/bbb")), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_namespace_at_its_limit_gets_no_more_checkpoints() {
        let dir = scratch("limit");
        let limited = Class {
            namespace_limit_gib: Some(1),
            ..class(&dir)
        };
        let full = held(&dir, "serving/qwen/aaa", 16, 0).join("image/pages-2.img");
        limited.room(&revision("serving/glm/bbb")).unwrap();
        File::create(full).unwrap().set_len(1 << 30).unwrap();
        assert!(limited.room(&revision("serving/glm/bbb")).is_err());
        limited.room(&revision("batch/glm/bbb")).unwrap();
        class(&dir).room(&revision("serving/glm/bbb")).unwrap();
        let cramped = Class {
            min_free_gib: u64::MAX >> 30,
            ..class(&dir)
        };
        assert!(cramped.room(&revision("batch/glm/bbb")).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn lru_eviction_reclaims_oldest_revisions_for_namespace_and_store_quotas() {
        let dir = scratch("lru-evict");
        let limited = Class {
            namespace_limit_gib: Some(1),
            store_limit_gib: Some(2),
            ..class(&dir)
        };
        let oldest = held(&dir, "serving/qwen/aaa", 16, 10);
        File::create(oldest.join("image/pages-2.img"))
            .unwrap()
            .set_len(600 << 20)
            .unwrap();
        let newer = held(&dir, "serving/qwen/bbb", 16, 2);
        File::create(newer.join("image/pages-2.img"))
            .unwrap()
            .set_len(600 << 20)
            .unwrap();

        // Namespace "serving" holds ~1.2 GiB > 1 GiB limit. Making room for a new
        // revision in "serving" evicts the oldest revision ("aaa") and keeps "bbb".
        let (room, evicted) = limited.make_room(&revision("serving/qwen/ccc")).unwrap();
        assert!(room.is_ok(), "{room:?}");
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].revision, revision("serving/qwen/aaa"));
        assert_eq!(evicted[0].reason, EvictionReason::NamespaceQuota);
        assert!(!oldest.exists() && newer.join("image").is_dir());

        // Now add two other namespaces each under the 1 GiB namespace cap so the
        // store total (~2.2 GiB) exceeds the 2 GiB store cap; store-wide LRU
        // evicts the oldest across all namespaces ("serving/qwen/bbb").
        let other1 = held(&dir, "batch/glm/ddd", 16, 1);
        File::create(other1.join("image/pages-2.img"))
            .unwrap()
            .set_len(800 << 20)
            .unwrap();
        let other2 = held(&dir, "eval/mistral/fff", 16, 1);
        File::create(other2.join("image/pages-2.img"))
            .unwrap()
            .set_len(800 << 20)
            .unwrap();
        let (room, evicted) = limited.make_room(&revision("team2/llama/eee")).unwrap();
        assert!(room.is_ok(), "{room:?}");
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].revision, revision("serving/qwen/bbb"));
        assert_eq!(evicted[0].reason, EvictionReason::StoreQuota);
        assert!(!newer.exists() && other1.join("image").is_dir() && other2.join("image").is_dir());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn active_staging_is_never_evicted_by_lru_or_sweep() {
        let dir = scratch("active-staging");
        let limited = Class {
            namespace_limit_gib: Some(1),
            retain_hours: Some(1),
            ..class(&dir)
        };
        let active = held(&dir, "serving/qwen/aaa", 16, 48);
        File::create(active.join("image/pages-2.img"))
            .unwrap()
            .set_len(1 << 30)
            .unwrap();
        fs::create_dir_all(active.join("incoming-pod-1")).unwrap();

        assert!(limited.sweep(SystemTime::now()).unwrap().is_empty());
        let (room, evicted) = limited.make_room(&revision("serving/qwen/bbb")).unwrap();
        assert!(evicted.is_empty());
        assert!(room.is_err());
        assert!(active.join("image").is_dir());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn check_publish_evicts_older_revisions_and_refuses_single_oversized_image() {
        let dir = scratch("check-publish");
        let limited = Class {
            namespace_limit_gib: Some(1),
            ..class(&dir)
        };
        let old = held(&dir, "serving/qwen/aaa", 16, 5);
        File::create(old.join("image/pages-2.img"))
            .unwrap()
            .set_len(700 << 20)
            .unwrap();

        let incoming_rev = revision("serving/qwen/bbb");
        let opened = RevisionStore::open(&dir, &incoming_rev, "pod1").unwrap();
        fs::create_dir_all(opened.staging_dir()).unwrap();
        File::create(opened.staging_dir().join("pages-1.img"))
            .unwrap()
            .set_len(500 << 20)
            .unwrap();

        // 700 MiB + 500 MiB > 1 GiB -> evicts old (700 MiB), then staged 500 MiB fits.
        let (ok, evicted) = limited.check_publish(&incoming_rev).unwrap();
        assert!(ok.is_ok(), "{ok:?}");
        assert_eq!(evicted.len(), 1);
        assert!(!old.exists());

        // Single staged image > 1 GiB cannot fit even with nothing else in the namespace.
        File::create(opened.staging_dir().join("pages-2.img"))
            .unwrap()
            .set_len(700 << 20)
            .unwrap();
        let (ok, evicted) = limited.check_publish(&incoming_rev).unwrap();
        assert!(ok.is_err());
        assert!(evicted.is_empty());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn zero_limits_and_retention_are_treated_as_unlimited() {
        let dir = scratch("zero-unlimited");
        let unlimited = Class {
            store_limit_gib: Some(0),
            namespace_limit_gib: Some(0),
            retain_hours: Some(0),
            ..class(&dir)
        };
        let old = held(&dir, "serving/qwen/aaa", 16, 1000);
        assert_eq!(unlimited.store_limit_bytes(), None);
        assert_eq!(unlimited.namespace_limit_bytes(), None);
        assert!(unlimited.sweep(SystemTime::now()).unwrap().is_empty());
        assert!(unlimited.evict_lru(None).unwrap().is_empty());
        assert!(unlimited.room(&revision("serving/qwen/bbb")).is_ok());
        assert!(old.join("image").is_dir());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn only_revisions_idle_past_the_retention_are_swept() {
        let dir = scratch("sweep");
        let kept = Class {
            retain_hours: Some(24),
            ..class(&dir)
        };
        let old = held(&dir, "serving/qwen/aaa", 1000, 25);
        let recent = held(&dir, "serving/qwen/bbb", 10, 23);
        let alone = held(&dir, "batch/glm/ccc", 100, 48);
        assert!(class(&dir).sweep(SystemTime::now()).unwrap().is_empty());
        let mut removed = kept.sweep(SystemTime::now()).unwrap();
        removed.sort_by_key(|(_, bytes)| *bytes);
        assert_eq!(
            removed,
            [
                (revision("batch/glm/ccc"), 100),
                (revision("serving/qwen/aaa"), 1000)
            ]
        );
        assert!(!old.exists() && !alone.exists() && recent.join("image").is_dir());
        assert!(!dir.join("batch").exists() && dir.join("serving/qwen").is_dir());
        assert!(kept.sweep(SystemTime::now()).unwrap().is_empty());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_pod_that_starts_marks_its_revision_used() {
        let dir = scratch("used");
        let kept = Class {
            retain_hours: Some(1),
            ..class(&dir)
        };
        let stale = held(&dir, "serving/qwen/aaa", 10, 5);
        RevisionStore::open(&dir, &revision("serving/qwen/aaa"), "another").unwrap();
        assert!(kept.sweep(SystemTime::now()).unwrap().is_empty());
        assert!(stale.join("image").is_dir());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn usage_adds_up_each_workloads_revisions() {
        let dir = scratch("usage");
        held(&dir, "serving/qwen/aaa", 1000, 0);
        held(&dir, "serving/qwen/bbb", 200, 0);
        held(&dir, "batch/glm/ccc", 30, 0);
        let usage = |namespace: &str, workload: &str, bytes, revisions| Usage {
            namespace: namespace.to_string(),
            workload: workload.to_string(),
            bytes,
            revisions,
        };
        assert_eq!(
            class(&dir).usage(),
            [
                usage("batch", "glm", 30, 1),
                usage("serving", "qwen", 1200, 2)
            ]
        );
        assert!(class(&dir.join("missing")).usage().is_empty());
        assert!(class(&dir).free_bytes().unwrap() > 0);
        fs::remove_dir_all(dir).unwrap();
    }

    fn open(root: &Path, pod: &str) -> RevisionStore {
        let key: RevisionKey = "serving/qwen3-8b/7b9f694bf8".parse().unwrap();
        RevisionStore::open(root, &key, pod).unwrap()
    }

    #[test]
    fn a_revision_name_parses_into_a_path_under_the_store() {
        let key: RevisionKey = "serving/qwen3-8b/7b9f694bf8".parse().unwrap();
        assert_eq!(key.to_string(), "serving/qwen3-8b/7b9f694bf8");
        assert_eq!(
            key.image_dir(Path::new("/store")),
            Path::new("/store/serving/qwen3-8b/7b9f694bf8/image")
        );
        for name in [
            "",
            "serving/qwen3-8b",
            "serving/qwen3-8b/7b9f694bf8/extra",
            "serving//7b9f694bf8",
            "../qwen3-8b/7b9f694bf8",
            "serving/../7b9f694bf8",
            "serving/.hidden/7b9f694bf8",
            "/etc/passwd/x",
            "serving/qwen 3/7b9f694bf8",
            "serving/qwen3-8b/7b9f\\694bf8",
        ] {
            assert!(name.parse::<RevisionKey>().is_err(), "{name:?}");
        }
    }

    fn key(role: Option<&str>, member: Option<u32>) -> RevisionKey {
        RevisionKey::new(
            "serving",
            Workload::new("qwen", role, member).unwrap(),
            "5d8c",
        )
        .unwrap()
    }

    #[test]
    fn roles_and_group_members_keep_their_own_revision_of_a_workload() {
        let cases = [
            (None, None, "serving/qwen/5d8c"),
            (Some("prefill"), None, "serving/qwen@prefill/5d8c"),
            (Some("decode"), None, "serving/qwen@decode/5d8c"),
            (None, Some(0), "serving/qwen+0/5d8c"),
            (Some("decode"), Some(0), "serving/qwen@decode+0/5d8c"),
            (Some("decode"), Some(12), "serving/qwen@decode+12/5d8c"),
        ];
        let keys: Vec<RevisionKey> = cases
            .iter()
            .map(|(role, member, name)| {
                let key = key(*role, *member);
                assert_eq!(key.to_string(), *name);
                assert_eq!(revision(name), key, "{name} parses back");
                assert_eq!(key.workload().member(), *member);
                key
            })
            .collect();
        for (i, a) in keys.iter().enumerate() {
            for b in &keys[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(
            key(Some("decode"), Some(1)).image_dir(Path::new("/store")),
            Path::new("/store/serving/qwen@decode+1/5d8c/image")
        );

        for (name, role) in [
            ("qwen", Some("")),
            ("qwen", Some("pre@fill")),
            ("qwen", Some("pre+fill")),
            ("qwen", Some(".hidden")),
            ("qwen", Some("pre/fill")),
            ("qw@en", None),
            ("qw+en", None),
            ("", Some("prefill")),
        ] {
            assert!(
                Workload::new(name, role, None).is_err(),
                "{name:?} {role:?}"
            );
        }
        for name in [
            "serving/qwen@/5d8c",
            "serving/@prefill/5d8c",
            "serving/qwen@pre@fill/5d8c",
            "serving/qwen@.prefill/5d8c",
            "serving/qwen+/5d8c",
            "serving/qwen+-1/5d8c",
            "serving/qwen+1x/5d8c",
            "serving/qwen+1+2/5d8c",
            "serving/qwen+99999999999/5d8c",
            "serving/qwen+1@decode/5d8c",
            "serving@x/qwen/5d8c",
            "serving/qwen/5d8c@x",
        ] {
            assert!(name.parse::<RevisionKey>().is_err(), "{name:?}");
        }
    }

    #[test]
    fn a_store_lists_each_role_of_a_workload_as_its_own_revision() {
        let dir = scratch("roles");
        held(&dir, "serving/qwen@prefill/5d8c", 10, 0);
        held(&dir, "serving/qwen@decode/5d8c", 20, 0);
        held(&dir, "serving/qwen@decode+1/5d8c", 20, 0);
        let mut found: Vec<String> = revisions(&dir)
            .into_iter()
            .map(|(revision, _)| revision.to_string())
            .collect();
        found.sort();
        assert_eq!(
            found,
            [
                "serving/qwen@decode+1/5d8c",
                "serving/qwen@decode/5d8c",
                "serving/qwen@prefill/5d8c"
            ]
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn room_is_checked_against_the_filesystem() {
        let dir = scratch("room");
        fs::create_dir_all(&dir).unwrap();
        ensure_room(&dir, 1).unwrap();
        assert!(ensure_room(&dir, u64::MAX).is_err());
        assert!(ensure_room(&dir.join("missing"), 1).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn dev_shm_is_detected_as_ram_backed() {
        assert!(crate::store::is_ram_backed(Path::new("/dev/shm")));
        assert!(!crate::store::is_ram_backed(Path::new("/nonexistent")));
    }

    #[test]
    fn a_directory_is_sized_through_its_subdirectories() {
        let dir = scratch("size");
        fs::create_dir_all(dir.join("img/deep")).unwrap();
        fs::write(dir.join("manifest.json"), [0; 10]).unwrap();
        fs::write(dir.join("img/pages-1.img"), [0; 1000]).unwrap();
        fs::write(dir.join("img/deep/core-1.img"), [0; 100]).unwrap();
        assert_eq!(directory_bytes(&dir), 1110);
        assert_eq!(directory_bytes(&dir.join("missing")), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_published_staging_directory_becomes_the_image() {
        let dir = scratch("publish");
        let store = open(&dir, "a");
        fs::create_dir_all(store.staging_dir().join("img")).unwrap();
        fs::write(store.staging_dir().join("img/pages-1.img"), "ours").unwrap();
        assert!(!store.image_ready());
        store.publish().unwrap();
        assert!(store.image_ready());
        assert!(!store.staging_dir().exists());
        assert_eq!(
            fs::read_to_string(store.image_dir().join("img/pages-1.img")).unwrap(),
            "ours"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_image_published_first_by_another_pod_stays() {
        let dir = scratch("race");
        let (ours, theirs) = (open(&dir, "a"), open(&dir, "b"));
        for (store, content) in [(&theirs, "theirs"), (&ours, "ours")] {
            fs::create_dir_all(store.staging_dir()).unwrap();
            fs::write(store.staging_dir().join("inventory.img"), content).unwrap();
            store.publish().unwrap();
        }
        assert_eq!(
            fs::read_to_string(ours.image_dir().join("inventory.img")).unwrap(),
            "theirs"
        );
        assert!(!ours.staging_dir().exists() && !theirs.staging_dir().exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn publishing_nothing_is_an_error() {
        let dir = scratch("nothing");
        assert!(open(&dir, "a").publish().is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failure_is_remembered_for_its_pod_only() {
        let dir = scratch("failure");
        let (ours, theirs) = (open(&dir, "a"), open(&dir, "b"));
        assert!(!ours.failed_before());
        ours.record_failure(&anyhow!("criu restore failed").context("restore"))
            .unwrap();
        assert!(ours.failed_before() && open(&dir, "a").failed_before());
        assert!(!theirs.failed_before());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_retired_image_is_gone_and_a_second_retirement_is_harmless() {
        let dir = scratch("retire");
        let (ours, theirs) = (open(&dir, "a"), open(&dir, "b"));
        fs::create_dir_all(ours.image_dir().join("img")).unwrap();
        fs::write(ours.image_dir().join("img/pages-1.img"), "stale").unwrap();
        fs::create_dir_all(dir.join("serving/qwen3-8b/7b9f694bf8/stale-a/old")).unwrap();
        ours.retire_image().unwrap();
        assert!(!ours.image_ready() && !theirs.image_ready());
        let left: Vec<String> = fs::read_dir(dir.join("serving/qwen3-8b/7b9f694bf8"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(left, [USED], "only the used marker is left");
        theirs.retire_image().unwrap();

        fs::create_dir_all(ours.staging_dir()).unwrap();
        fs::write(ours.staging_dir().join("inventory.img"), "fresh").unwrap();
        ours.publish().unwrap();
        assert_eq!(
            fs::read_to_string(theirs.image_dir().join("inventory.img")).unwrap(),
            "fresh",
            "a recapture publishes where the stale image was"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_recapture_is_remembered_for_the_revision_on_this_node() {
        let dir = scratch("recapture");
        let (ours, theirs) = (open(&dir, "a"), open(&dir, "b"));
        assert_eq!(ours.recaptured_for().unwrap(), None);
        ours.record_recapture(&environment()).unwrap();
        assert_eq!(theirs.recaptured_for().unwrap(), Some(environment()));
        ours.record_recapture(&with_driver("590.1")).unwrap();
        assert_eq!(theirs.recaptured_for().unwrap(), Some(with_driver("590.1")));
        assert_eq!(
            revisions(&dir).len(),
            1,
            "the marker is not mistaken for a revision"
        );
        fs::write(dir.join("serving/qwen3-8b/7b9f694bf8/recaptured"), "{").unwrap();
        assert!(theirs.recaptured_for().is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    fn attempt(image: ImageId, pod: &str, step: Option<Step>) -> Attempt {
        Attempt {
            image,
            pod: pod.to_string(),
            outcome: match step {
                Some(step) => Outcome::Failed {
                    step: Some(step),
                    error: format!("{step} failed"),
                },
                None => Outcome::Restored,
            },
        }
    }

    #[test]
    fn distinct_pods_failing_in_image_steps_since_the_last_restore_count() {
        let (image, older) = (ImageId::draw(), ImageId::draw());
        let failed = |pod, step| attempt(image, pod, Some(step));
        let count = |attempts: &[Attempt]| failing_pods(attempts, &image).len();
        assert_eq!(count(&[]), 0);
        assert_eq!(
            count(&[
                failed("a", Step::CriuRestore),
                failed("b", Step::CudaRestore)
            ]),
            2
        );
        assert_eq!(
            count(&[
                failed("a", Step::CriuRestore),
                failed("a", Step::CriuRestore)
            ]),
            1,
            "the same pod counts once"
        );
        assert_eq!(
            count(&[
                failed("a", Step::CriuRestore),
                attempt(image, "c", None),
                failed("b", Step::CriuRestore),
            ]),
            1,
            "a restore that worked resets the count"
        );
        assert_eq!(
            count(&[
                attempt(older, "a", Some(Step::CriuRestore)),
                attempt(older, "b", Some(Step::CriuRestore)),
                failed("c", Step::CriuRestore),
            ]),
            1,
            "failures of an older image do not count"
        );
        assert_eq!(
            count(&[
                failed("a", Step::CriuRestore),
                attempt(older, "c", None),
                failed("b", Step::CuinterposeRestore),
            ]),
            2,
            "a restore of an older image does not reset the count"
        );
        assert_eq!(
            count(&[
                failed("a", Step::VllmRestore),
                failed("b", Step::VllmRestore),
                failed("c", Step::CopySharedMemoryIn),
            ]),
            1,
            "vLLM restore failures do not count"
        );
        let outside = Attempt {
            outcome: Outcome::Failed {
                step: None,
                error: "mount the image".to_string(),
            },
            ..attempt(image, "a", None)
        };
        assert_eq!(count(&[outside, failed("b", Step::CriuRestore)]), 1);
    }

    #[test]
    fn restores_are_recorded_one_line_each_and_cut_down_when_one_works() {
        let dir = scratch("attempts");
        let (ours, theirs, third) = (open(&dir, "a"), open(&dir, "b"), open(&dir, "c"));
        let image = ImageId::draw();
        assert!(ours.attempts().unwrap().is_empty());
        ours.record_restore_failure(
            image,
            Some(Step::CriuRestore),
            &anyhow!("exit status 1").context("criu restore"),
        )
        .unwrap();
        third
            .record_restore_failure(image, Some(Step::CudaRestore), &anyhow!("CUDA restore"))
            .unwrap();
        let log = dir.join("serving/qwen3-8b/7b9f694bf8/restores");
        let text = fs::read_to_string(&log).unwrap();
        assert_eq!(text.lines().count(), 2);
        let first: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(
            first,
            serde_json::json!({
                "image": image.to_string(),
                "pod": "a",
                "outcome": "failed",
                "step": "criu_restore",
                "error": "criu restore: exit status 1"
            })
        );
        let before = ours.attempts().unwrap();
        assert_eq!(ours.failing_pods(&image).unwrap(), 2);

        theirs.record_restored(image).unwrap();
        let mut uncut = before.clone();
        uncut.push(attempt(image, "b", None));
        assert_eq!(ours.attempts().unwrap(), [attempt(image, "b", None)]);
        assert_eq!(
            fs::read_to_string(&log).unwrap().lines().count(),
            1,
            "a restore that works cuts the log down to itself"
        );
        assert_eq!(
            ours.failing_pods(&image).unwrap(),
            failing_pods(&uncut, &image).len(),
            "cutting the log down changes no count"
        );

        ours.record_restore_failure(image, None, &anyhow!("mount the image"))
            .unwrap();
        third
            .record_restore_failure(image, Some(Step::CriuRestore), &anyhow!("short read"))
            .unwrap();
        let wanted = [
            attempt(image, "b", None),
            Attempt {
                image,
                pod: "a".to_string(),
                outcome: Outcome::Failed {
                    step: None,
                    error: "mount the image".to_string(),
                },
            },
            Attempt {
                image,
                pod: "c".to_string(),
                outcome: Outcome::Failed {
                    step: Some(Step::CriuRestore),
                    error: "short read".to_string(),
                },
            },
        ];
        assert_eq!(theirs.attempts().unwrap(), wanted);
        assert_eq!(ours.failing_pods(&image).unwrap(), 1);
        let text = fs::read_to_string(&log).unwrap();
        fs::write(&log, format!("{text}{{\"image\": \"cut")).unwrap();
        assert_eq!(
            ours.attempts().unwrap(),
            wanted,
            "a line cut short is skipped"
        );
        assert!(
            !dir.join("serving/qwen3-8b/7b9f694bf8/restores.new")
                .exists(),
            "no rewrite is left behind"
        );
        assert_eq!(
            revisions(&dir).len(),
            1,
            "the log is not mistaken for a revision"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn appends_from_many_threads_survive_rewrites() {
        let dir = scratch("racing");
        let image = ImageId::draw();
        let other = ImageId::draw();
        std::thread::scope(|threads| {
            for pod in 0..8 {
                let dir = &dir;
                threads.spawn(move || {
                    let store = open(dir, &format!("pod-{pod}"));
                    for _ in 0..25 {
                        store
                            .record_restore_failure(other, Some(Step::CriuRestore), &anyhow!("x"))
                            .unwrap();
                    }
                });
            }
            let dir = &dir;
            threads.spawn(move || {
                let store = open(dir, "winner");
                for _ in 0..25 {
                    store.record_restored(image).unwrap();
                }
            });
        });
        let store = open(&dir, "reader");
        let text = fs::read_to_string(dir.join("serving/qwen3-8b/7b9f694bf8/restores")).unwrap();
        let attempts = store.attempts().unwrap();
        assert_eq!(
            attempts.len(),
            text.lines().count(),
            "every line is whole:\n{text}"
        );
        assert!(attempts.len() <= 8 * 25 + 1);
        assert!(
            attempts
                .iter()
                .all(|attempt| attempt.image == other || attempt.outcome == Outcome::Restored),
            "{attempts:?}"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    fn take(store: &RevisionStore, image: ImageId) {
        fs::create_dir_all(store.image_dir().join("img")).unwrap();
        fs::write(store.image_dir().join("img/pages-1.img"), "pages").unwrap();
        fs::write(
            Manifest::path(&store.image_dir()),
            format!(r#"{{"image": "{image}", "root": 57, "gpus": [], "address": "10.0.2.165"}}"#),
        )
        .unwrap();
    }

    #[test]
    fn a_condemned_image_is_gone_and_its_evidence_stays() {
        let dir = scratch("condemn");
        let (ours, theirs) = (open(&dir, "a"), open(&dir, "b"));
        let image = ImageId::draw();
        take(&ours, image);
        ours.record_restore_failure(image, Some(Step::CriuRestore), &anyhow!("short read"))
            .unwrap();
        ours.record_restore_failure(ImageId::draw(), Some(Step::CriuRestore), &anyhow!("other"))
            .unwrap();
        let mut log = vec![b'x'; 10_000];
        log.extend_from_slice(b"Error (criu/pagemap.c:1): short read");
        assert!(ours.condemn(&image, &log).unwrap());
        assert!(!ours.image_ready() && !theirs.image_ready());
        let classes = Classes::load(class(&dir), None).unwrap();
        assert_eq!(
            classes.image_of(&"serving/qwen3-8b/7b9f694bf8".parse().unwrap()),
            None,
            "a condemned image is not offered to peers"
        );
        assert_eq!(theirs.condemned().unwrap(), [image].into());
        let evidence = dir.join(format!("serving/qwen3-8b/7b9f694bf8/condemned/{image}"));
        let kept = fs::read(evidence.join("restore.log")).unwrap();
        assert_eq!(kept.len(), RESTORE_LOG_TAIL);
        assert!(kept.ends_with(b"short read"));
        let restores = fs::read_to_string(evidence.join("restores")).unwrap();
        assert_eq!(
            restores.lines().count(),
            1,
            "only this image's restores are kept"
        );
        assert!(restores.contains("short read"), "{restores}");
        let left = theirs.attempts().unwrap();
        assert_eq!(left.len(), 1, "the condemned image's lines leave the log");
        assert_ne!(left[0].image, image);
        assert_eq!(
            theirs.failing_pods(&left[0].image).unwrap(),
            1,
            "another image's count is unchanged"
        );
        assert_eq!(Manifest::load(&evidence).unwrap().image, Some(image));
        assert!(
            !dir.join("serving/qwen3-8b/7b9f694bf8/condemning-a")
                .exists()
        );
        assert!(
            !theirs.condemn(&image, b"").unwrap(),
            "a second condemn of the same image finds it gone"
        );

        let fresh = ImageId::draw();
        take(&theirs, fresh);
        assert!(
            !ours.condemn(&image, b"").unwrap(),
            "a condemn that lost the race leaves the new image alone"
        );
        assert!(ours.image_ready());
        assert_eq!(theirs.condemned().unwrap(), [image].into());
        fs::create_dir_all(dir.join("serving/qwen3-8b/7b9f694bf8/condemned/not-an-id")).unwrap();
        assert_eq!(theirs.condemned().unwrap(), [image].into());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn captures_are_abandoned_for_one_environment() {
        let dir = scratch("abandon");
        let (ours, theirs) = (open(&dir, "a"), open(&dir, "b"));
        assert_eq!(ours.abandoned_for().unwrap(), None);
        ours.record_abandon(&environment()).unwrap();
        assert_eq!(theirs.abandoned_for().unwrap(), Some(environment()));
        assert_eq!(
            theirs.recaptured_for().unwrap(),
            None,
            "a marker of its own"
        );
        ours.record_abandon(&with_driver("590.1")).unwrap();
        assert_eq!(theirs.abandoned_for().unwrap(), Some(with_driver("590.1")));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_pods_that_condemn_an_image_are_at_least_one() {
        let two: CondemnAfter = "2".parse().unwrap();
        assert!(!two.reached_by(0) && !two.reached_by(1));
        assert!(two.reached_by(2) && two.reached_by(3));
        assert_eq!(two.to_string(), "2");
        let one: CondemnAfter = "1".parse().unwrap();
        assert!(one.reached_by(1));
        for text in ["0", "-2", "two", ""] {
            assert!(text.parse::<CondemnAfter>().is_err(), "{text:?}");
        }
    }

    #[test]
    fn a_pulled_checkpoint_is_published_only_if_it_fits_and_was_not_condemned() {
        let dir = scratch("pulled");
        let store = open(&dir, "a");
        let node = environment();
        let pulled = |image: Option<ImageId>, environment: Option<serde_json::Value>| {
            fs::create_dir_all(store.staging_dir().join("img")).unwrap();
            let mut manifest = serde_json::json!({
                "root": 57, "gpus": [], "address": "10.0.2.165",
            });
            if let Some(image) = image {
                manifest["image"] = image.to_string().into();
            }
            if let Some(environment) = environment {
                manifest["environment"] = environment;
            }
            fs::write(
                Manifest::path(store.staging_dir()),
                serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
        };
        let here = || Some(serde_json::to_value(environment()).unwrap());
        let (bad, good) = (ImageId::draw(), ImageId::draw());
        let condemned = [bad].into();

        pulled(Some(bad), here());
        assert_eq!(
            store.publish_pulled(&node, &condemned).unwrap(),
            Some(format!("this node condemned image {bad}"))
        );
        assert!(!store.image_ready() && !store.staging_dir().exists());

        pulled(
            Some(good),
            Some(serde_json::to_value(with_driver("590.1")).unwrap()),
        );
        let refused = store.publish_pulled(&node, &condemned).unwrap();
        assert!(
            refused
                .as_deref()
                .is_some_and(|reason| reason.contains("NVIDIA driver 590.1")),
            "{refused:?}"
        );
        assert!(!store.image_ready() && !store.staging_dir().exists());

        pulled(None, here());
        assert_eq!(
            store.publish_pulled(&node, &condemned).unwrap().as_deref(),
            Some("it records no image id")
        );

        fs::create_dir_all(store.staging_dir()).unwrap();
        assert!(
            store.publish_pulled(&node, &condemned).unwrap().is_some(),
            "a pull without a manifest is dropped"
        );
        assert!(!store.staging_dir().exists());

        pulled(Some(good), here());
        assert_eq!(store.publish_pulled(&node, &condemned).unwrap(), None);
        assert!(store.image_ready());
        assert_eq!(
            Manifest::load(&store.image_dir()).unwrap().image,
            Some(good)
        );
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn reservations_prevent_concurrent_namespace_oversubscription() {
        let dir = scratch("reservations");
        fs::create_dir_all(&dir).unwrap();
        let mut class = class(&dir);
        class.namespace_limit_gib = Some(1);
        let budgets = Arc::new(super::Budgets::default());
        let first = revision("team/model/aaa");
        let second = revision("team/model/bbb");
        let size = 600 * 1024 * 1024;
        let held = budgets.reserve(&class, &first, size).unwrap();
        assert!(budgets.reserve(&class, &second, size).is_err());
        let in_flight = Arc::clone(&held);
        drop(held);
        assert!(
            budgets.reserve(&class, &second, size).is_err(),
            "worker still holds its reservation"
        );
        drop(in_flight);
        let _next = budgets.reserve(&class, &second, size).unwrap();
        assert!(budgets.reserve(&class, &first, u64::MAX).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_capture_over_its_reservation_is_never_accepted() {
        let dir = scratch("oversized");
        fs::create_dir_all(&dir).unwrap();
        let key = revision("team/model/aaa");
        let store = RevisionStore::open(&dir, &key, "pod").unwrap();
        fs::create_dir_all(store.staging_dir()).unwrap();
        let budgets = Arc::new(super::Budgets::default());
        let held = budgets.reserve(&class(&dir), &key, 1024).unwrap();
        let write = async {
            File::create(store.staging_dir().join("pages.img"))
                .unwrap()
                .set_len(1025)
                .unwrap();
            Ok(())
        };
        assert!(
            super::within_budget(&held, store.staging_dir(), write)
                .await
                .is_err()
        );
        assert!(!store.image_ready());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn retention_skips_active_checkpoints_until_the_last_reader_leaves() {
        let dir = scratch("active-retention");
        let store = RevisionStore::open(&dir, &revision("team/model/aaa"), "pod").unwrap();
        let mut class = class(&dir);
        class.retain_hours = Some(1);
        let later = SystemTime::now() + Duration::from_secs(7200);
        let reader = super::ActiveRevision::pin(&store.dir).unwrap();
        assert!(class.sweep(later).unwrap().is_empty());
        drop(store);
        assert!(class.sweep(later).unwrap().is_empty());
        drop(reader);
        assert_eq!(class.sweep(later).unwrap().len(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn store_startup_is_exclusive_private_and_cleans_only_interrupted_work() {
        let dir = scratch("store-startup");
        let classes = Classes::load(class(&dir), None).unwrap();
        assert_eq!(
            fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        let owner = classes.lock().unwrap();
        assert!(classes.lock().is_err());
        let key = revision("team/model/aaa");
        let store = RevisionStore::open(&dir, &key, "pod").unwrap();
        fs::create_dir_all(store.staging_dir()).unwrap();
        fs::write(store.staging_dir().join("pages.img"), b"partial").unwrap();
        fs::create_dir_all(store.image_dir()).unwrap();
        fs::write(store.image_dir().join("pages.img"), b"published").unwrap();
        // Startup cleanup is performed before any readers are created.
        drop(store);
        classes.clean_interrupted().unwrap();
        assert!(!key.dir(&dir).join("incoming-pod").exists());
        assert_eq!(
            fs::read(key.image_dir(&dir).join("pages.img")).unwrap(),
            b"published"
        );
        drop(owner);
        assert!(classes.lock().is_ok());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_invalid_pod_uid_never_creates_a_directory() {
        let dir = scratch("hostile-uid");
        for uid in ["", "..", "../outside", "a/b", "/absolute", ".hidden"] {
            assert!(RevisionStore::open(&dir, &revision("team/model/aaa"), uid).is_err());
            assert!(!dir.exists());
        }
    }
}
