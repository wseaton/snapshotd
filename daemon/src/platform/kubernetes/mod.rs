//! Kubernetes/CRI adapter. Only this boundary knows API objects and kubelet sockets.
pub mod access;
mod cri;
mod fingerprint;
mod identity;
mod podresources;

use super::{ContainerRuntime, Platform, Sandbox, WorkloadIdentity};
use crate::access::Authorizer;
use crate::cuda::GpuUuid;
use crate::node::fingerprint::Fingerprint;
use anyhow::{Context, Result};
#[cfg(feature = "nixl")]
use k8s_openapi::api::core::v1::Node;
#[cfg(feature = "nixl")]
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::warn;

pub struct Kubernetes {
    client: Option<kube::Client>,
    runtime_socket: PathBuf,
    pod_resources_socket: PathBuf,
}

impl Kubernetes {
    pub async fn connect(runtime_socket: PathBuf, pod_resources_socket: PathBuf) -> Self {
        let client = match kube::Client::try_default().await {
            Ok(client) => Some(client),
            Err(error) => {
                warn!(%error, "Kubernetes identity client unavailable; workloads will cold boot");
                None
            }
        };
        Self::new(client, runtime_socket, pod_resources_socket)
    }

    pub fn new(
        client: Option<kube::Client>,
        runtime_socket: PathBuf,
        pod_resources_socket: PathBuf,
    ) -> Self {
        Self {
            client,
            runtime_socket,
            pod_resources_socket,
        }
    }

    fn client(&self) -> Result<&kube::Client> {
        self.client
            .as_ref()
            .context("Kubernetes API client unavailable")
    }
}

#[tonic::async_trait]
impl Platform for Kubernetes {
    async fn runtime(&self) -> Result<Box<dyn ContainerRuntime>> {
        Ok(Box::new(cri::Runtime::connect(&self.runtime_socket).await?))
    }
    async fn identity(&self, sandbox: &Sandbox) -> Result<WorkloadIdentity> {
        Ok(identity::identity(self.client()?, sandbox).await?)
    }
    async fn fingerprint(
        &self,
        sandbox: &Sandbox,
        container: &str,
        pid: i32,
    ) -> Result<Fingerprint> {
        let client = self.client()?;
        let mut runtime = cri::Runtime::connect(&self.runtime_socket).await?;
        fingerprint::of(client, &mut runtime, sandbox, container, pid).await
    }
    async fn gpus(&self, sandbox: &Sandbox, container: &str) -> Result<Vec<GpuUuid>> {
        podresources::gpus(
            &self.pod_resources_socket,
            &sandbox.namespace,
            &sandbox.name,
            container,
        )
        .await
    }
    #[cfg(feature = "nixl")]
    async fn node_labels(&self, node: &str) -> Result<BTreeMap<String, String>> {
        Ok(kube::Api::<Node>::all(self.client()?.clone())
            .get(node)
            .await
            .with_context(|| format!("read node {node}"))?
            .metadata
            .labels
            .unwrap_or_default())
    }
    fn authorizer(&self) -> Result<Arc<dyn Authorizer>> {
        Ok(Arc::new(access::KubernetesAuthorizer(
            self.client()?.clone(),
        )))
    }
}
