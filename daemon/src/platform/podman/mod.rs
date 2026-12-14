//! Rootful, standalone Podman. Registration and authority come from local policy.
mod api;
mod policy;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::OpenOptions;
use std::io::Read;
use std::net::IpAddr;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{ContainerIdentity, ContainerRuntime, Platform, Sandbox, WorkloadIdentity};
use crate::access::Authorizer;
use crate::cuda::{self, GpuUuid};
use crate::node::fingerprint::{FORMAT, Fingerprint, digest};
use crate::store::Owner;
use api::Api;
use policy::{Policy, PolicyFile, Workload};

#[derive(Clone)]
pub struct Labels {
    pub workload: String,
    pub revision: String,
    pub job: String,
    pub container: String,
}

#[derive(Clone)]
pub struct Podman {
    api: Api,
    policy: PolicyFile,
    labels: Labels,
}

impl Podman {
    pub async fn connect(socket: PathBuf, policy: PathBuf, labels: Labels) -> Result<Self> {
        ensure!(socket.is_absolute(), "Podman socket path must be absolute");
        ensure!(
            !labels.workload.is_empty()
                && !labels.revision.is_empty()
                && !labels.job.is_empty()
                && !labels.container.is_empty()
                && labels.workload != labels.revision
                && labels.workload != labels.job
                && labels.revision != labels.job,
            "Podman workload, revision and job labels must be distinct and nonempty"
        );
        let backend = Self {
            api: Api(socket),
            policy: policy::file(&policy),
            labels,
        };
        backend.policy.load()?;
        let info: Value = backend.api.get("info").await?;
        ensure!(
            info.pointer("/host/security/rootless") == Some(&Value::Bool(false)),
            "only rootful Podman is supported"
        );
        ensure!(
            info.pointer("/host/cgroupVersion").and_then(Value::as_str) == Some("v2"),
            "Podman requires cgroup v2"
        );
        Ok(backend)
    }

    async fn inspect(&self, id: &str) -> Result<Inspection> {
        ensure!(
            id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid Podman container ID"
        );
        let value: Value = self.api.get(&format!("containers/{id}/json")).await?;
        let inspection = Inspection(value);
        ensure!(
            inspection.text("/Id")? == id,
            "Podman returned another container"
        );
        Ok(inspection)
    }

    async fn registered(&self, sandbox: &Sandbox) -> Result<(Inspection, Policy, Workload)> {
        let p = self.policy.load()?;
        ensure!(
            sandbox.namespace == p.namespace && sandbox.uid == sandbox.id,
            "workload scope changed"
        );
        let i = self.inspect(&sandbox.id).await?;
        ensure!(
            i.text("/Name")?.trim_start_matches('/') == sandbox.name,
            "container name changed"
        );
        let w = p.workload(&sandbox.name)?.clone();
        i.running()?;
        ensure!(
            i.image()? == w.image,
            "container image does not match the policy pin"
        );
        isolation(&i)?;
        ensure!(
            sandbox.annotations.get("snapshotd.internal/policy") == Some(&policy_stamp(&p, &w)?),
            "workload policy changed; restart the daemon to apply identity changes"
        );
        Ok((i, p, w))
    }
}

struct Inspection(Value);
impl Inspection {
    fn text(&self, path: &str) -> Result<&str> {
        self.0
            .pointer(path)
            .and_then(Value::as_str)
            .with_context(|| format!("Podman inspect lacks {path}"))
    }
    fn running(&self) -> Result<(i32, &str)> {
        ensure!(
            self.0.pointer("/State/Running") == Some(&Value::Bool(true))
                && self.0.pointer("/State/Paused") == Some(&Value::Bool(false)),
            "container is not running"
        );
        let pid = self
            .0
            .pointer("/State/Pid")
            .and_then(Value::as_i64)
            .and_then(|p| i32::try_from(p).ok())
            .filter(|p| *p > 0)
            .context("container has no host PID")?;
        let started = self.text("/State/StartedAt")?;
        ensure!(!started.is_empty(), "container start identity is missing");
        Ok((pid, started))
    }
    fn image(&self) -> Result<String> {
        let raw = self.text("/Image")?;
        let id = if raw.starts_with("sha256:") {
            raw.to_string()
        } else {
            format!("sha256:{raw}")
        };
        ensure!(digest(&id), "Podman image configuration ID must be sha256");
        Ok(id)
    }
    fn address(&self) -> Result<IpAddr> {
        let networks = self
            .0
            .pointer("/NetworkSettings/Networks")
            .and_then(Value::as_object)
            .context("missing Podman networks")?;
        ensure!(
            networks.len() == 1,
            "standalone checkpointing requires one bridge network"
        );
        let network = networks.values().next().context("missing network")?;
        let ip = network
            .get("IPAddress")
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
            .context("container has no IPv4 address")?;
        Ok(ip.parse()?)
    }
    fn sandbox(&self, p: &Policy, w: &Workload, labels: &Labels) -> Result<Sandbox> {
        let mut values = HashMap::new();
        if w.checkpoint {
            values.insert(labels.workload.clone(), w.name.clone());
            values.insert(labels.revision.clone(), w.revision.clone());
        }
        if let Some(job) = &w.job {
            values.insert(labels.job.clone(), job.clone());
        }
        Ok(Sandbox {
            id: self.text("/Id")?.into(),
            uid: self.text("/Id")?.into(),
            namespace: p.namespace.clone(),
            name: self.text("/Name")?.trim_start_matches('/').into(),
            labels: values,
            annotations: HashMap::from([("snapshotd.internal/policy".into(), policy_stamp(p, w)?)]),
        })
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Listed {
    id: String,
    names: Vec<String>,
}

#[tonic::async_trait]
impl ContainerRuntime for Podman {
    async fn sandboxes(&mut self, label: &str) -> Result<Vec<Sandbox>> {
        let p = self.policy.load()?;
        let listed: Vec<Listed> = self.api.get("containers/json?all=false").await?;
        let mut result = Vec::new();
        for c in listed {
            let Some(w) = c
                .names
                .iter()
                .find_map(|name| p.workload(name.trim_start_matches('/')).ok())
            else {
                continue;
            };
            let i = self.inspect(&c.id).await?;
            if i.running().is_err() {
                continue;
            }
            // Recheck the exact inspected name; never trust a list/inspect race.
            let w_current = p.workload(i.text("/Name")?.trim_start_matches('/'))?;
            ensure!(
                w.name == w_current.name,
                "container registration changed during discovery"
            );
            let sandbox = i.sandbox(&p, w, &self.labels)?;
            if sandbox.labels.contains_key(label) {
                result.push(sandbox);
            }
        }
        Ok(result)
    }
    async fn address(&mut self, sandbox: &Sandbox) -> Result<IpAddr> {
        self.registered(sandbox).await?.0.address()
    }
    async fn pid(&mut self, sandbox: &Sandbox, container: &str) -> Result<Option<i32>> {
        Ok(ContainerRuntime::identity(self, sandbox, container)
            .await?
            .map(|i| i.pid))
    }
    async fn identity(
        &mut self,
        sandbox: &Sandbox,
        container: &str,
    ) -> Result<Option<ContainerIdentity>> {
        ensure!(
            container == self.labels.container,
            "unknown logical container"
        );
        let (i, _, _) = self.registered(sandbox).await?;
        Ok(Some(ContainerIdentity {
            id: sandbox.id.clone(),
            pid: i.running()?.0,
            image: i.image()?,
        }))
    }
    async fn pids(&mut self, sandbox: &Sandbox) -> Result<Vec<i32>> {
        Ok(vec![self.registered(sandbox).await?.0.running()?.0])
    }
}

#[tonic::async_trait]
impl Platform for Podman {
    async fn runtime(&self) -> Result<Box<dyn ContainerRuntime>> {
        Ok(Box::new(self.clone()))
    }
    async fn identity(&self, sandbox: &Sandbox) -> Result<WorkloadIdentity> {
        let (_, p, w) = self.registered(sandbox).await?;
        Ok(WorkloadIdentity {
            namespace: p.namespace.clone(),
            name: sandbox.name.clone(),
            uid: sandbox.id.clone(),
            service_account: format!("podman:{}:{}", p.authority, w.principal),
            subject: p.principal(&w),
            owner: Some(Owner {
                api_version: "podman.snapshot.llm-d.ai/v1".into(),
                kind: "LocalWorkload".into(),
                name: w.name.clone(),
                uid: format!("{}:{}", p.authority, w.name),
            }),
        })
    }
    async fn fingerprint(
        &self,
        sandbox: &Sandbox,
        container: &str,
        pid: i32,
    ) -> Result<Fingerprint> {
        ensure!(
            container == self.labels.container,
            "unknown logical container"
        );
        let (i, p, w) = self.registered(sandbox).await?;
        let (observed, started) = i.running()?;
        ensure!(observed == pid, "container restarted before fingerprinting");
        let resolved = fingerprint(&i, &p, &w, network_files(&i, pid)?)?;
        let (again, current_policy, current_workload) = self.registered(sandbox).await?;
        ensure!(
            again.running()? == (pid, started) && again.image()? == i.image()?,
            "container restarted during fingerprinting"
        );
        ensure!(
            fingerprint(
                &again,
                &current_policy,
                &current_workload,
                network_files(&again, pid)?
            )? == resolved,
            "container configuration or policy changed during fingerprinting"
        );
        Ok(resolved)
    }
    async fn gpus(&self, sandbox: &Sandbox, container: &str) -> Result<Vec<GpuUuid>> {
        ensure!(
            container == self.labels.container,
            "unknown logical container"
        );
        let (i, _, w) = self.registered(sandbox).await?;
        let pid = i.running()?.0;
        let devices = std::fs::read_dir(format!("/proc/{pid}/root/dev"))?
            .collect::<std::io::Result<Vec<_>>>()?;
        let visible: BTreeSet<_> = devices
            .iter()
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .filter_map(|s| s.strip_prefix("nvidia").and_then(|n| n.parse::<u32>().ok()))
            .collect();
        if w.gpus.is_empty() {
            ensure!(
                visible.is_empty(),
                "GPU devices are visible but local policy allocates none"
            );
            return Ok(vec![]);
        }
        let wanted: Vec<GpuUuid> = w.gpus.iter().map(|id| id.parse()).collect::<Result<_>>()?;
        let node = cuda::node_gpus()?;
        let allocated = cuda::pick(&node, &wanted)?;
        let expected: BTreeSet<_> = allocated.iter().map(|gpu| gpu.minor).collect();
        ensure!(
            visible == expected,
            "visible GPU devices do not match local policy allocation"
        );
        Ok(wanted)
    }
    #[cfg(feature = "nixl")]
    async fn node_labels(&self, _: &str) -> Result<BTreeMap<String, String>> {
        Ok(self.policy.load()?.node_labels)
    }
    fn authorizer(&self) -> Result<Arc<dyn Authorizer>> {
        self.policy.load()?;
        Ok(Arc::new(self.policy.clone()))
    }
}

fn nonempty(v: Option<&Value>) -> bool {
    v.is_some_and(|v| match v {
        Value::Null => false,
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::String(s) => !s.is_empty(),
        _ => true,
    })
}

fn fingerprint(
    i: &Inspection,
    p: &Policy,
    w: &Workload,
    network_files: Value,
) -> Result<Fingerprint> {
    ensure!(
        i.image()? == w.image,
        "container image does not match the policy pin"
    );
    isolation(i)?;
    for field in ["Secrets", "EnvSecrets"] {
        ensure!(
            !nonempty(i.0.pointer(&format!("/Config/{field}"))),
            "Podman secrets cannot be checkpointed"
        );
    }
    let mounts =
        i.0.get("Mounts")
            .and_then(Value::as_array)
            .context("missing mount configuration")?;
    for mount in mounts {
        if mount.get("Type").and_then(Value::as_str) != Some("tmpfs") {
            ensure!(
                mount.get("RW") == Some(&Value::Bool(false)) && w.model_digest != "none",
                "external mounts require read-only access and an immutable model digest"
            );
        }
    }
    let mut config =
        i.0.get("Config")
            .and_then(Value::as_object)
            .context("missing container configuration")?
            .clone();
    config.remove("CreateCommand"); // CLI spelling and instance name are not process inputs.
    config.remove("Image"); // The image configuration digest is pinned separately.
    let env = config
        .get_mut("Env")
        .and_then(Value::as_array_mut)
        .context("missing environment")?;
    let mut keys = BTreeSet::new();
    for entry in env.iter() {
        let entry = entry.as_str().context("non-string environment")?;
        let (key, _) = entry.split_once('=').context("malformed environment")?;
        ensure!(
            keys.insert(key.to_string()),
            "duplicate environment variable"
        );
    }
    env.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    let mut host =
        i.0.get("HostConfig")
            .and_then(Value::as_object)
            .context("missing host configuration")?
            .clone();
    host.remove("ContainerIDFile"); // Supervisor bookkeeping, not mounted in the process.
    let networks: Vec<_> =
        i.0.pointer("/NetworkSettings/Networks")
            .and_then(Value::as_object)
            .context("missing networks")?
            .keys()
            .collect();
    let configuration = hash(
        json!({"platform":"podman/v1", "authority":p.authority, "namespace":p.namespace,
        "principal":w.principal, "workload":w.name, "config":config, "host":host, "mounts":mounts,
        "networks":networks, "networkFiles":network_files, "gpus":w.gpus,
        "runtime":i.0.get("OCIRuntime"), "caps":i.0.get("EffectiveCaps")}),
    )?;
    Ok(Fingerprint {
        format: FORMAT,
        image: w.image.clone(),
        configuration,
        model: w.model_digest.clone(),
    })
}

fn isolation(i: &Inspection) -> Result<()> {
    ensure!(
        i.text("/Pod")?.is_empty() && !nonempty(i.0.get("Dependencies")),
        "Podman pods and shared-container dependencies are not supported"
    );
    ensure!(
        i.0.pointer("/HostConfig/Privileged") == Some(&Value::Bool(false)),
        "privileged workloads are not checkpointable"
    );
    ensure!(
        i.text("/HostConfig/PidMode")? == "private" && i.text("/HostConfig/UTSMode")? == "private",
        "private PID and UTS namespaces are required"
    );
    ensure!(
        matches!(i.text("/HostConfig/IpcMode")?, "private" | "shareable"),
        "shared IPC namespace is unsupported"
    );
    ensure!(
        matches!(i.text("/HostConfig/UsernsMode")?, "" | "host"),
        "user namespace remapping is unsupported"
    );
    ensure!(
        i.text("/HostConfig/NetworkMode")? == "bridge",
        "one private bridge network is required"
    );
    i.address()?;
    Ok(())
}

fn hash(v: Value) -> Result<String> {
    fn canonical(v: Value) -> Value {
        match v {
            Value::Object(map) => Value::Object(
                map.into_iter()
                    .map(|(k, v)| (k, canonical(v)))
                    .collect::<BTreeMap<_, _>>()
                    .into_iter()
                    .collect(),
            ),
            Value::Array(values) => Value::Array(values.into_iter().map(canonical).collect()),
            value => value,
        }
    }
    Ok(format!(
        "sha256:{}",
        hex::encode(openssl::sha::sha256(&serde_json::to_vec(&canonical(v))?))
    ))
}

fn network_files(i: &Inspection, pid: i32) -> Result<Value> {
    let mut files = BTreeMap::new();
    for (field, name) in [("HostsPath", "hosts"), ("ResolvConfPath", "resolv.conf")] {
        if !i.text(&format!("/{field}"))?.is_empty() {
            let file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(format!("/proc/{pid}/root/etc/{name}"))?;
            ensure!(
                file.metadata()?.is_file(),
                "network configuration is not a regular file"
            );
            let mut bytes = Vec::new();
            file.take(65537).read_to_end(&mut bytes)?;
            ensure!(bytes.len() <= 65536, "network configuration exceeds 64 KiB");
            files.insert(name, hex::encode(openssl::sha::sha256(&bytes)));
        }
    }
    Ok(serde_json::to_value(files)?)
}

fn policy_stamp(p: &Policy, w: &Workload) -> Result<String> {
    hash(
        json!({"authority":p.authority,"namespace":p.namespace,"workload":w.name,"revision":w.revision,
        "principal":w.principal,"image":w.image,"model":w.model_digest,"gpus":w.gpus,"job":w.job,"checkpoint":w.checkpoint}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn inspection() -> Inspection {
        Inspection(serde_json::from_str(include_str!("fixtures/inspect.json")).unwrap())
    }
    fn policy() -> Policy {
        serde_json::from_value(json!({"version":1,"authority":"test-host","namespace":"podman-test",
            "workloads":[{"name":"model","revision":"v1","principal":"worker","containers":["snapshotd-podman-probe"],
                "image":inspection().image().unwrap(),"model_digest":"none","read_checkpoint":true}]})).unwrap()
    }
    fn resolved(i: &Inspection) -> Result<Fingerprint> {
        let p = policy();
        fingerprint(i, &p, &p.workloads[0], json!({}))
    }

    #[test]
    fn instance_metadata_and_environment_order_do_not_change_compatibility() {
        let original = inspection();
        let expected = resolved(&original).unwrap();
        let mut changed = inspection();
        changed.0["Id"] = "b".repeat(64).into();
        changed.0["Name"] = "replacement".into();
        changed.0["Config"]["CreateCommand"] = json!(["different", "CLI", "spelling"]);
        changed.0["Config"]["Image"] = "another-tag-for-the-same-image".into();
        changed.0["Config"]["Env"].as_array_mut().unwrap().reverse();
        assert_eq!(resolved(&changed).unwrap(), expected);
    }

    #[test]
    fn process_and_host_inputs_are_bound_to_the_fingerprint() {
        let expected = resolved(&inspection()).unwrap();
        for (path, value) in [
            ("/Config/Hostname", json!("another-host")),
            ("/Config/Cmd", json!(["different"])),
            ("/Config/Env", json!(["MODEL=other"])),
            ("/HostConfig/SecurityOpt", json!(["label=type:other_t"])),
            ("/HostConfig/Memory", json!(1073741824)),
        ] {
            let mut changed = inspection();
            *changed.0.pointer_mut(path).unwrap() = value;
            assert_ne!(resolved(&changed).unwrap(), expected, "{path}");
        }
        let p = policy();
        assert_ne!(
            fingerprint(&inspection(), &p, &p.workloads[0], json!({"hosts":"new"})).unwrap(),
            expected
        );
    }

    #[test]
    fn unsafe_or_unverifiable_inputs_are_refused() {
        for (path, value) in [
            ("/HostConfig/Privileged", json!(true)),
            ("/HostConfig/PidMode", json!("host")),
            ("/HostConfig/NetworkMode", json!("host")),
            ("/HostConfig/UsernsMode", json!("auto")),
            ("/Pod", json!("pod-id")),
            ("/Mounts", json!([{"Type":"bind","RW":true}])),
            ("/Image", json!("f".repeat(64))),
            ("/Config/Env", json!(["A=1", "A=2"])),
        ] {
            let mut changed = inspection();
            *changed.0.pointer_mut(path).unwrap() = value;
            assert!(resolved(&changed).is_err(), "{path}");
        }
        let mut changed = inspection();
        changed.0["Config"]["Secrets"] = json!([{"Name":"credential"}]);
        assert!(resolved(&changed).is_err());
    }

    #[test]
    fn registration_overrides_spoofed_runtime_labels_and_stamps_policy_identity() {
        let mut i = inspection();
        i.0["Config"]["Labels"] = json!({"workload":"spoofed","revision":"foreign"});
        let mut p = policy();
        let labels = Labels {
            workload: "workload".into(),
            revision: "revision".into(),
            job: "job".into(),
            container: "main".into(),
        };
        let a = i.sandbox(&p, &p.workloads[0], &labels).unwrap();
        assert_eq!(a.labels["workload"], "model");
        assert_eq!(a.labels["revision"], "v1");
        let mut time_only = p.clone();
        time_only.workloads[0].checkpoint = false;
        time_only.workloads[0].job = Some("training".into());
        let job = i
            .sandbox(&time_only, &time_only.workloads[0], &labels)
            .unwrap();
        assert!(!job.labels.contains_key("workload"));
        assert_eq!(job.labels["job"], "training");
        p.workloads[0].read_checkpoint = false;
        assert_eq!(
            a.annotations,
            i.sandbox(&p, &p.workloads[0], &labels).unwrap().annotations
        );
        p.workloads[0].principal = "another".into();
        assert_ne!(
            a.annotations,
            i.sandbox(&p, &p.workloads[0], &labels).unwrap().annotations
        );
    }
}
