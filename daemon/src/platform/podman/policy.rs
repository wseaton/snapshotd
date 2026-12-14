use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use crate::access::{AccessError, Authorizer, Permission, Subject, Verdict};
use crate::cuda::GpuUuid;
use crate::node::fingerprint::digest;
use crate::store::{RevisionKey, Workload as StoreWorkload};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub version: u32,
    pub authority: String,
    pub namespace: String,
    pub workloads: Vec<Workload>,
    #[serde(default)]
    pub clients: Vec<Client>,
    #[serde(default)]
    pub node_labels: BTreeMap<String, String>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    pub name: String,
    pub revision: String,
    pub principal: String,
    pub containers: Vec<String>,
    /// Podman's immutable image configuration ID, normalized to sha256:hex.
    pub image: String,
    pub model_digest: String,
    #[serde(default)]
    pub gpus: Vec<String>,
    #[serde(default)]
    pub job: Option<String>,
    #[serde(default)]
    pub read_checkpoint: bool,
    /// Disable node checkpoint discovery for time-slice-only processes.
    #[serde(default = "checkpoint_default")]
    pub checkpoint: bool,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Client {
    pub name: String,
    pub token_sha256: String,
    pub audience: String,
    pub expires_unix: u64,
    pub permissions: Vec<Grant>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grant {
    pub namespace: String,
    pub resource: String,
    pub subresource: Option<String>,
    pub name: Option<String>,
    pub verb: String,
}

fn checkpoint_default() -> bool {
    true
}

pub fn part(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
        && !value.starts_with('.')
}

impl Policy {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1 && part(&self.authority),
            "unsupported policy version or invalid authority"
        );
        ensure!(
            self.namespace.starts_with("podman-") && part(&self.namespace),
            "Podman namespace must start with podman-"
        );
        ensure!(
            self.node_labels
                .iter()
                .all(|(k, v)| !k.is_empty() && !v.is_empty()),
            "empty topology label"
        );
        let mut names = BTreeSet::new();
        let mut containers = BTreeSet::new();
        for w in &self.workloads {
            ensure!(
                part(&w.name) && part(&w.principal) && names.insert(&w.name),
                "invalid or duplicate workload/principal"
            );
            RevisionKey::new(
                &self.namespace,
                StoreWorkload::new(&w.name, None, None)?,
                &w.revision,
            )?;
            ensure!(
                digest(&w.image),
                "workload image must be sha256:<image configuration ID>"
            );
            ensure!(
                w.model_digest == "none" || digest(&w.model_digest),
                "invalid model digest"
            );
            ensure!(
                !w.containers.is_empty(),
                "workload needs exact container names"
            );
            for name in &w.containers {
                ensure!(
                    part(name) && containers.insert(name),
                    "invalid or multiply registered container name"
                );
            }
            ensure!(
                w.job.as_ref().is_none_or(|job| part(job)),
                "invalid job name"
            );
            let gpu_ids: BTreeSet<_> = w
                .gpus
                .iter()
                .map(|id| id.parse::<GpuUuid>())
                .collect::<Result<_>>()?;
            ensure!(gpu_ids.len() == w.gpus.len(), "duplicate GPU allocation");
        }
        let mut clients = BTreeSet::new();
        let mut tokens = BTreeSet::new();
        for c in &self.clients {
            ensure!(
                part(&c.name) && clients.insert(&c.name) && tokens.insert(&c.token_sha256),
                "duplicate client or credential"
            );
            ensure!(
                digest(&c.token_sha256)
                    && matches!(
                        c.audience.as_str(),
                        "snapshotd-peers" | "snapshotd-timeslice"
                    ),
                "invalid client token digest or audience"
            );
            for g in &c.permissions {
                ensure!(
                    g.namespace == self.namespace
                        || (g.namespace.is_empty() && g.resource == "timeslicenodes"),
                    "grant is outside this policy's scope"
                );
                ensure!(
                    part(&g.resource)
                        && part(&g.verb)
                        && g.name.as_ref().is_none_or(|n| part(n))
                        && g.subresource.as_ref().is_none_or(|n| part(n)),
                    "invalid permission"
                );
            }
        }
        Ok(())
    }

    pub fn workload(&self, container: &str) -> Result<&Workload> {
        self.workloads
            .iter()
            .find(|w| w.containers.iter().any(|name| name == container))
            .context("container is not registered in local policy")
    }

    pub fn principal(&self, w: &Workload) -> Subject {
        Subject {
            user: format!("podman:{}:workload:{}", self.authority, w.principal),
            uid: Some(self.authority.clone()),
            groups: vec![],
            extra: None,
        }
    }
}

/// Reopen every decision so atomic replacement revokes grants without a restart.
#[derive(Clone)]
pub struct PolicyFile(pub PathBuf);

impl PolicyFile {
    pub fn load(&self) -> Result<Policy> {
        let path = &self.0;
        ensure!(path.is_absolute(), "policy path must be absolute");
        for parent in path.ancestors().skip(1) {
            let meta = std::fs::symlink_metadata(parent)?;
            ensure!(
                meta.is_dir() && meta.uid() == 0 && meta.mode() & 0o022 == 0,
                "policy directories must be root-owned, not symlinks, and not group/world writable"
            );
        }
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .context("open local policy")?;
        let bytes = read_policy(file)?;
        let policy: Policy = serde_json::from_slice(&bytes).context("parse local policy")?;
        policy.validate()?;
        Ok(policy)
    }
}

fn read_policy(file: File) -> Result<Vec<u8>> {
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.uid() == 0 && meta.mode() & 0o022 == 0,
        "policy must be a root-owned regular file without group/world write access"
    );
    let mut bytes = Vec::new();
    file.take(1024 * 1024 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 1024 * 1024, "local policy exceeds 1 MiB");
    Ok(bytes)
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(u64::MAX, |d| d.as_secs())
}

impl Policy {
    fn authenticate(&self, token: &str, audience: &str, at: u64) -> Result<Subject, AccessError> {
        if token.len() < 32 || token.len() > 16384 || token.chars().any(char::is_whitespace) {
            return Err(AccessError::Authentication("malformed local bearer token"));
        }
        let p = self;
        let hash = format!(
            "sha256:{}",
            hex::encode(openssl::sha::sha256(token.as_bytes()))
        );
        let c = p
            .clients
            .iter()
            .find(|c| {
                c.audience == audience
                    && c.expires_unix > at
                    && openssl::memcmp::eq(c.token_sha256.as_bytes(), hash.as_bytes())
            })
            .ok_or(AccessError::Authentication(
                "invalid, expired or wrong-audience token",
            ))?;
        Ok(Subject {
            user: format!("podman:{}:client:{}", p.authority, c.name),
            uid: Some(format!("{}:{hash}", c.audience)),
            groups: vec![],
            extra: None,
        })
    }

    fn require(
        &self,
        subject: &Subject,
        permission: Permission,
        at: u64,
    ) -> Result<(), AccessError> {
        let p = self;
        let allowed = p.clients.iter().any(|c| {
            c.expires_unix > at
                && subject.user == format!("podman:{}:client:{}", p.authority, c.name)
                && subject.uid.as_ref() == Some(&format!("{}:{}", c.audience, c.token_sha256))
                && c.permissions.iter().any(|g| grant_matches(g, &permission))
        });
        if allowed {
            Ok(())
        } else {
            Err(AccessError::Forbidden)
        }
    }

    fn may_read(&self, subject: &Subject, revision: &RevisionKey) -> Result<Verdict, AccessError> {
        let p = self;
        let allowed = p.workloads.iter().any(|w| {
            w.checkpoint
                && w.read_checkpoint
                && *subject == p.principal(w)
                && revision.to_string() == format!("{}/{}/{}", p.namespace, w.name, w.revision)
        });
        Ok(if allowed {
            Verdict::Allowed
        } else {
            Verdict::Denied("local policy does not grant checkpoint access".into())
        })
    }
}

#[tonic::async_trait]
impl Authorizer for PolicyFile {
    async fn authenticate(&self, token: &str, audience: &str) -> Result<Subject, AccessError> {
        self.load()
            .map_err(|_| AccessError::Unavailable)?
            .authenticate(token, audience, now())
    }
    async fn require(&self, subject: &Subject, permission: Permission) -> Result<(), AccessError> {
        self.load()
            .map_err(|_| AccessError::Unavailable)?
            .require(subject, permission, now())
    }
    async fn may_read(
        &self,
        subject: &Subject,
        revision: &RevisionKey,
    ) -> Result<Verdict, AccessError> {
        self.load()
            .map_err(|_| AccessError::Unavailable)?
            .may_read(subject, revision)
    }
}

fn grant_matches(g: &Grant, p: &Permission) -> bool {
    g.namespace == p.namespace
        && g.resource == p.resource
        && g.subresource == p.subresource
        && g.verb == p.verb
        && (g.name.is_none() || g.name == p.name)
}

// Kept here to make the filesystem trust boundary explicit in the public constructor.
pub fn file(path: &Path) -> PolicyFile {
    PolicyFile(path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::permission;
    use serde_json::json;
    const TOKEN: &str = "a-256-bit-random-token-would-go-here-for-production";
    fn policy() -> Policy {
        serde_json::from_value(json!({"version":1,"authority":"host","namespace":"podman-test",
            "workloads":[{"name":"model","revision":"v1","principal":"worker","containers":["one"],
                "image":format!("sha256:{}","a".repeat(64)),"model_digest":"none","read_checkpoint":true}],
            "clients":[{"name":"operator","token_sha256":format!("sha256:{}",hex::encode(openssl::sha::sha256(TOKEN.as_bytes()))),
                "audience":"snapshotd-timeslice","expires_unix":200,
                "permissions":[{"namespace":"podman-test","resource":"timeslicejobs","subresource":"snapshot","name":"job","verb":"update"}]}]})).unwrap()
    }
    fn snapshot() -> Permission {
        permission(
            "podman-test",
            "timeslicejobs",
            Some("snapshot"),
            Some("job"),
            "update",
        )
    }
    #[test]
    fn local_tokens_enforce_audience_expiry_scope_name_action_and_revocation() {
        let mut p = policy();
        p.validate().unwrap();
        let caller = p.authenticate(TOKEN, "snapshotd-timeslice", 100).unwrap();
        assert!(p.require(&caller, snapshot(), 100).is_ok());
        assert!(p.authenticate(TOKEN, "snapshotd-peers", 100).is_err());
        assert!(p.authenticate(TOKEN, "snapshotd-timeslice", 200).is_err());
        assert!(
            p.authenticate(&"x".repeat(32), "snapshotd-timeslice", 100)
                .is_err()
        );
        for permission in [
            permission(
                "podman-other",
                "timeslicejobs",
                Some("snapshot"),
                Some("job"),
                "update",
            ),
            permission(
                "podman-test",
                "timeslicejobs",
                Some("snapshot"),
                Some("another"),
                "update",
            ),
            permission(
                "podman-test",
                "timeslicejobs",
                Some("restore"),
                Some("job"),
                "update",
            ),
            permission("", "timeslicenodes", None, None, "get"),
        ] {
            assert!(p.require(&caller, permission, 100).is_err());
        }
        p.clients[0].audience = "snapshotd-peers".into();
        assert!(p.require(&caller, snapshot(), 100).is_err());
        p.clients.clear();
        assert!(p.require(&caller, snapshot(), 100).is_err());
    }
    #[test]
    fn checkpoint_access_requires_the_registered_principal_exact_revision_and_live_grant() {
        let mut p = policy();
        let principal = p.principal(&p.workloads[0]);
        let revision: RevisionKey = "podman-test/model/v1".parse().unwrap();
        assert_eq!(p.may_read(&principal, &revision).unwrap(), Verdict::Allowed);
        for name in [
            "podman-other/model/v1",
            "podman-test/model/v2",
            "podman-test/other/v1",
        ] {
            assert!(matches!(
                p.may_read(&principal, &name.parse().unwrap()).unwrap(),
                Verdict::Denied(_)
            ));
        }
        p.workloads[0].read_checkpoint = false;
        assert!(matches!(
            p.may_read(&principal, &revision).unwrap(),
            Verdict::Denied(_)
        ));
    }
    #[test]
    fn ambiguous_registrations_and_unpinned_images_are_invalid() {
        let mut p = policy();
        p.workloads.push(p.workloads[0].clone());
        assert!(p.validate().is_err());
        let mut p = policy();
        p.workloads[0].image = "latest".into();
        assert!(p.validate().is_err());
        let mut p = policy();
        p.namespace = "default".into();
        assert!(p.validate().is_err());
        let mut p = policy();
        p.clients[0].permissions[0].namespace = "podman-other".into();
        assert!(p.validate().is_err());
    }
}
