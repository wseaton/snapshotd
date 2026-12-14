//! Host integration contracts. The checkpoint engine never trusts discovery labels
//! as identity; each platform must independently verify identity and immutable inputs.
pub mod kubernetes;
pub mod podman;

#[derive(Clone, Copy, Debug, Default, clap::ValueEnum)]
pub enum Backend {
    #[default]
    Kubernetes,
    Podman,
}

use crate::access::Authorizer;
use crate::cuda::GpuUuid;
use crate::node::fingerprint::Fingerprint;
use crate::store::{Attestation, Owner, RevisionKey};
use anyhow::Result;
#[cfg(feature = "nixl")]
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sandbox {
    pub id: String,
    pub uid: String,
    pub namespace: String,
    pub name: String,
    pub labels: HashMap<String, String>,
    pub annotations: HashMap<String, String>,
}

pub struct ContainerIdentity {
    pub id: String,
    pub pid: i32,
    pub image: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkloadIdentity {
    pub namespace: String,
    pub name: String,
    pub uid: String,
    pub service_account: String,
    pub subject: crate::access::Subject,
    /// `None` for a pod that no controller owns.
    pub owner: Option<Owner>,
}

impl WorkloadIdentity {
    pub fn attestation(&self, revision: &RevisionKey) -> Attestation {
        Attestation {
            fingerprint: None,
            namespace: self.namespace.clone(),
            pod: self.name.clone(),
            uid: self.uid.clone(),
            service_account: self.service_account.clone(),
            owner: self.owner.clone(),
            revision: revision.to_string(),
        }
    }
}

/// One connection per watcher/operation, avoiding a global runtime lock.
#[tonic::async_trait]
pub trait ContainerRuntime: Send {
    async fn sandboxes(&mut self, label: &str) -> Result<Vec<Sandbox>>;
    async fn address(&mut self, sandbox: &Sandbox) -> Result<IpAddr>;
    async fn pid(&mut self, sandbox: &Sandbox, container: &str) -> Result<Option<i32>>;
    async fn identity(
        &mut self,
        sandbox: &Sandbox,
        container: &str,
    ) -> Result<Option<ContainerIdentity>>;
    async fn pids(&mut self, sandbox: &Sandbox) -> Result<Vec<i32>>;
}

/// Platform authority, independent of how Linux processes are checkpointed.
/// Errors must fail closed: no identity, fingerprint, or GPU allocation is inferred.
#[tonic::async_trait]
pub trait Platform: Send + Sync {
    async fn runtime(&self) -> Result<Box<dyn ContainerRuntime>>;
    async fn identity(&self, sandbox: &Sandbox) -> Result<WorkloadIdentity>;
    async fn fingerprint(
        &self,
        sandbox: &Sandbox,
        container: &str,
        pid: i32,
    ) -> Result<Fingerprint>;
    async fn gpus(&self, sandbox: &Sandbox, container: &str) -> Result<Vec<GpuUuid>>;
    #[cfg(feature = "nixl")]
    async fn node_labels(&self, node: &str) -> Result<BTreeMap<String, String>>;
    /// A missing authority is an error, never an anonymous/allow-all fallback.
    fn authorizer(&self) -> Result<Arc<dyn Authorizer>>;
}
