//! Content identity for checkpoint reuse. Mutable external inputs fail closed.
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use k8s_openapi::api::core::v1::{Pod, PodSpec};
use kube::api::{Api, ApiResource, DynamicObject, GroupVersionKind};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::cri::{ContainerIdentity, Runtime, Sandbox};

pub const MODEL_DIGEST: &str = "snapshot.llm-d.ai/model-digest";
const FORMAT: u32 = 1;
const RUNTIME_IDENTITY: &str = "snapshot.llm-d.ai/runtime-identity-volume";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fingerprint {
    pub format: u32,
    pub image: String,
    pub configuration: String,
    /// Operator-declared digest of an immutable model artifact, or `none`.
    pub model: String,
}

fn digest(value: &str) -> bool {
    value.strip_prefix("sha256:").is_some_and(|hash| {
        hash.len() == 64
            && hash
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    })
}

fn image_digest(reference: &str) -> Result<String> {
    let value = reference
        .rsplit_once('@')
        .map_or(reference, |(_, digest)| digest);
    let value = value
        .strip_prefix("docker-pullable://")
        .or_else(|| value.strip_prefix("containerd://"))
        .or_else(|| value.strip_prefix("docker://"))
        .unwrap_or(value);
    if !digest(value) {
        bail!("the runtime did not resolve an immutable sha256 image digest");
    }
    Ok(value.to_string())
}

impl Fingerprint {
    pub fn valid(&self) -> bool {
        self.format == FORMAT
            && digest(&self.image)
            && digest(&self.configuration)
            && (self.model == "none" || digest(&self.model))
    }
}

/// Canonical JSON: object keys sort recursively, array order remains meaningful.
fn canonical(value: Value) -> Value {
    match value {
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

fn hash(value: Value) -> Result<String> {
    Ok(format!(
        "sha256:{}",
        hex::encode(openssl::sha::sha256(&serde_json::to_vec(&canonical(
            value
        ))?))
    ))
}

// The kubelet's injected API credentials rotate and must never be checkpointed
// into a workload that uses them. Require automountServiceAccountToken: false.
fn configuration(spec: &PodSpec, container: &str) -> Result<Value> {
    if spec.automount_service_account_token != Some(false) {
        bail!(
            "checkpointing requires automountServiceAccountToken: false; rotating credentials cannot be reused"
        );
    }
    if spec.enable_service_links != Some(false) {
        bail!(
            "checkpointing requires enableServiceLinks: false; injected service environment is mutable"
        );
    }
    let target = spec
        .containers
        .iter()
        .find(|c| c.name == container)
        .context("target container missing from API pod")?;
    if spec.containers.len() != 1 {
        bail!("checkpoint fingerprinting currently requires a single application container");
    }
    let mut config = serde_json::to_value(target)?;
    // Tags are merely locators; the runtime-resolved image digest is hashed separately.
    config
        .as_object_mut()
        .context("container configuration")?
        .remove("image");
    let volumes = spec.volumes.clone().unwrap_or_default();
    let mut pod = serde_json::to_value(spec)?;
    let object = pod.as_object_mut().context("pod configuration")?;
    // Placement changes across replicas; every other PodSpec input is retained.
    object.remove("nodeName");
    object.remove("containers");
    object.remove("volumes");
    // Runtime archives retain UID/GID and sticky-directory modes. Older
    // file-only checkpoints must not be reused by this storage layout.
    Ok(json!({"container": config, "volumes": volumes, "pod": pod, "runtimeArchive": 1}))
}

/// An opt-in identity directory is rebound by kubelet, never restored as model data.
/// Consumers must reopen these files after restore instead of caching their contents.
fn runtime_identity(config: &Value, name: Option<&str>) -> Result<Option<usize>> {
    let Some(name) = name else { return Ok(None) };
    let volumes = config["volumes"]
        .as_array()
        .context("volume configuration")?;
    let index = volumes
        .iter()
        .position(|volume| volume["name"] == name)
        .context("runtime identity volume does not exist")?;
    let volume = &volumes[index];
    ensure!(
        volume.as_object().is_some_and(|v| v.len() == 2),
        "runtime identity must be a dedicated downwardAPI volume"
    );
    let projection = volume["downwardAPI"]
        .as_object()
        .context("runtime identity must be a downwardAPI volume")?;
    ensure!(
        projection
            .keys()
            .all(|key| ["defaultMode", "items"].contains(&key.as_str())),
        "unsupported runtime identity projection"
    );
    let mode = projection
        .get("defaultMode")
        .and_then(Value::as_u64)
        .unwrap_or(0o644);
    ensure!(
        [0o444, 0o644].contains(&mode),
        "runtime identity files must be readable and not executable"
    );
    let items = volume["downwardAPI"]["items"]
        .as_array()
        .context("runtime identity items")?;
    ensure!(
        items.len() == 3,
        "runtime identity requires name, namespace, and uid"
    );
    for (path, field) in [
        ("name", "metadata.name"),
        ("namespace", "metadata.namespace"),
        ("uid", "metadata.uid"),
    ] {
        let item = items
            .iter()
            .find(|item| item["path"] == path)
            .context("missing runtime identity field")?;
        let mut expected = json!({"path": path, "fieldRef": {"fieldPath": field}});
        if item["fieldRef"].get("apiVersion").is_some() {
            expected["fieldRef"]["apiVersion"] = json!("v1");
        }
        ensure!(
            *item == expected,
            "runtime identity allows only pod name, namespace, and uid files"
        );
    }
    let mounts: Vec<_> = config["container"]["volumeMounts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|mount| mount["name"] == name)
        .collect();
    ensure!(
        mounts.len() == 1,
        "runtime identity must have one application mount"
    );
    let mount = mounts[0];
    ensure!(
        mount["readOnly"] == true
            && mount["mountPath"] == "/run/snapshotd/podinfo"
            && mount.get("subPath").is_none()
            && mount.get("subPathExpr").is_none(),
        "runtime identity requires a read-only directory mount at /run/snapshotd/podinfo, without subPath"
    );
    for kind in ["initContainers", "ephemeralContainers"] {
        for container in config["pod"][kind].as_array().into_iter().flatten() {
            ensure!(
                !container["volumeMounts"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|mount| mount["name"] == name),
                "runtime identity is for application lifecycle hooks only"
            );
        }
    }
    Ok(Some(index))
}

/// Collect references, refusing dynamic projections that cannot be made immutable.
fn references(value: &Value, found: &mut BTreeSet<(String, String)>) -> Result<()> {
    match value {
        Value::Object(map) => {
            for (key, value) in map {
                if [
                    "fieldRef",
                    "resourceFieldRef",
                    "downwardAPI",
                    "serviceAccountToken",
                    "clusterTrustBundle",
                    "podCertificate",
                ]
                .contains(&key.as_str())
                {
                    bail!("dynamic {key} input is not checkpointable");
                }
                let kind = match key.as_str() {
                    "configMapKeyRef" | "configMapRef" | "configMap" => Some("ConfigMap"),
                    "secretKeyRef" | "secretRef" | "secret" => Some("Secret"),
                    _ => None,
                };
                if let Some(kind) = kind {
                    let name = value
                        .get("name")
                        .or_else(|| value.get("secretName"))
                        .and_then(Value::as_str)
                        .context("configuration reference has no name")?;
                    found.insert((kind.to_string(), name.to_string()));
                }
                references(value, found)?;
            }
        }
        Value::Array(array) => {
            for value in array {
                references(value, found)?;
            }
        }
        _ => {}
    }
    Ok(())
}

pub async fn of(
    client: &kube::Client,
    runtime: &mut Runtime,
    sandbox: &Sandbox,
    container: &str,
    pid: i32,
    cache_dir: Option<&str>,
) -> Result<Fingerprint> {
    let running = runtime
        .identity(sandbox, container)
        .await?
        .context("container is no longer running")?;
    if running.pid != pid {
        bail!("container restarted while resolving workload fingerprint");
    }
    // CRI sees a new process before kubelet has necessarily published its ID.
    // Wait for positive API agreement; never interpret missing status as trust.
    let pod = await_container_status(
        client,
        sandbox,
        container,
        &running.id,
        Duration::from_secs(10),
    )
    .await?;
    let current = runtime
        .identity(sandbox, container)
        .await?
        .context("container stopped while waiting for API status")?;
    if current.id != running.id || current.pid != pid {
        bail!("container restarted while waiting for API status");
    }
    resolve(client, sandbox, container, pid, pod, current, cache_dir).await
}

async fn await_container_status(
    client: &kube::Client,
    sandbox: &Sandbox,
    container: &str,
    id: &str,
    budget: Duration,
) -> Result<Pod> {
    tokio::time::timeout(budget, async {
        let api = Api::<Pod>::namespaced(client.clone(), &sandbox.namespace);
        loop {
            let pod = api.get(&sandbox.name).await?;
            if pod.metadata.uid.as_deref() != Some(&sandbox.uid) {
                bail!("pod changed while waiting for API container status");
            }
            let observed = pod
                .status
                .as_ref()
                .and_then(|s| s.container_statuses.as_ref())
                .and_then(|statuses| statuses.iter().find(|s| s.name == container))
                .and_then(|status| status.container_id.as_deref())
                .and_then(|id| id.split_once("://").map(|(_, id)| id));
            if observed == Some(id) {
                return Ok(pod);
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    })
    .await
    .context("API container identity did not catch up to the runtime before the deadline")?
}

async fn resolve(
    client: &kube::Client,
    sandbox: &Sandbox,
    container: &str,
    pid: i32,
    pod: Pod,
    running: ContainerIdentity,
    cache_dir: Option<&str>,
) -> Result<Fingerprint> {
    if pod.metadata.uid.as_deref() != Some(&sandbox.uid) {
        bail!("pod changed while resolving workload fingerprint");
    }
    if running.pid != pid {
        bail!("container restarted while resolving workload fingerprint");
    }
    let status = pod
        .status
        .as_ref()
        .and_then(|s| s.container_statuses.as_ref())
        .and_then(|statuses| statuses.iter().find(|s| s.name == container))
        .context("API container status is not available")?;
    if status
        .container_id
        .as_deref()
        .and_then(|id| id.split_once("://").map(|(_, id)| id))
        != Some(running.id.as_str())
    {
        bail!("API and runtime container identities differ");
    }
    let image = image_digest(&running.image)?;
    let model = pod
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(MODEL_DIGEST))
        .context("model-digest annotation is required (sha256:<digest> or none)")?
        .clone();
    if model != "none" && !digest(&model) {
        bail!("model-digest must be sha256:<64 lowercase hex digits> or none");
    }
    let identity_volume = pod
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(RUNTIME_IDENTITY));
    let spec = pod.spec.context("pod has no spec")?;
    let mut config = configuration(&spec, container)?;
    if let Some(path) = cache_dir {
        super::cache::validate(&config, path)?;
        config["preservedCache"] = json!({"format": 1, "path": path});
    }
    let runtime_identity_index = runtime_identity(&config, identity_volume.map(String::as_str))?;
    for (index, volume) in config["volumes"]
        .as_array()
        .context("volume configuration")?
        .iter()
        .enumerate()
    {
        if Some(index) == runtime_identity_index {
            continue;
        }
        let object = volume.as_object().context("volume object")?;
        let external = object.keys().any(|key| {
            !["name", "emptyDir", "configMap", "secret", "projected"].contains(&key.as_str())
        });
        if external {
            if model == "none" {
                bail!("externally mounted artifacts require a model content digest");
            }
            let name = volume["name"].as_str().context("volume name")?;
            for mount in config["container"]["volumeMounts"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|m| m["name"] == name)
            {
                if mount["readOnly"] != true {
                    bail!("external model mount {name} must be read-only");
                }
            }
            if config["container"]["volumeDevices"]
                .as_array()
                .is_some_and(|v| !v.is_empty())
            {
                bail!("raw block devices cannot be fingerprinted");
            }
        }
    }
    let mut refs = BTreeSet::new();
    let mut reference_config = config.clone();
    if let Some(index) = runtime_identity_index {
        reference_config["volumes"]
            .as_array_mut()
            .context("volume configuration")?
            .remove(index);
        config["runtimeIdentity"] = json!({"format": 1, "volume": identity_volume});
    }
    references(&reference_config, &mut refs)?;
    let mut inputs = BTreeMap::new();
    for (kind, name) in refs {
        let resource = ApiResource::from_gvk(&GroupVersionKind::gvk("", "v1", &kind));
        let object =
            Api::<DynamicObject>::namespaced_with(client.clone(), &sandbox.namespace, &resource)
                .get(&name)
                .await?;
        if object.data.get("immutable").and_then(Value::as_bool) != Some(true) {
            bail!("{kind} {name} must be immutable before checkpointing");
        }
        // Hash data, never persist secret values or API responses in manifests/logs.
        inputs.insert(
            format!("{kind}/{name}"),
            hash(json!({"uid": object.metadata.uid, "data": object.data}))?,
        );
    }
    let mut init_images = BTreeMap::new();
    for init in spec.init_containers.iter().flatten() {
        let status = pod
            .status
            .as_ref()
            .and_then(|s| s.init_container_statuses.as_ref())
            .and_then(|statuses| statuses.iter().find(|s| s.name == init.name))
            .context("init container image identity is unavailable")?;
        init_images.insert(init.name.clone(), image_digest(&status.image_id)?);
    }
    let configuration = hash(json!({"spec": config, "inputs": inputs, "initImages": init_images}))?;
    Ok(Fingerprint {
        format: FORMAT,
        image,
        configuration,
        model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_and_malformed_digests_are_not_immutable() {
        for value in [
            "vllm:latest",
            "sha256:abc",
            "docker://abc",
            "sha256:../../escape",
        ] {
            assert!(image_digest(value).is_err());
        }
        let digest = format!("sha256:{}", "a".repeat(64));
        assert_eq!(
            image_digest(&format!("repo/model@{digest}")).unwrap(),
            digest
        );
    }

    #[test]
    fn configuration_hash_changes_with_inputs_but_not_object_key_order() {
        assert_eq!(
            hash(json!({"b":2,"a":1})).unwrap(),
            hash(json!({"a":1,"b":2})).unwrap()
        );
        assert_ne!(
            hash(json!({"args":["--model","a"]})).unwrap(),
            hash(json!({"args":["--model","b"]})).unwrap()
        );
        assert_ne!(
            hash(json!({"env":{"TOKEN":"a"}})).unwrap(),
            hash(json!({"env":{"TOKEN":"b"}})).unwrap()
        );
    }

    #[test]
    fn references_require_immutable_data_and_reject_rotating_inputs() {
        let mut found = BTreeSet::new();
        references(&json!({"env":[{"valueFrom":{"secretKeyRef":{"name":"key","key":"value"}}}], "volumes":[{"configMap":{"name":"config"}}]}), &mut found).unwrap();
        assert_eq!(
            found,
            BTreeSet::from([
                ("Secret".into(), "key".into()),
                ("ConfigMap".into(), "config".into())
            ])
        );
        for key in ["fieldRef", "serviceAccountToken", "downwardAPI"] {
            assert!(references(&json!({key:{}}), &mut BTreeSet::new()).is_err());
        }
    }

    #[test]
    fn default_credential_and_service_injection_fail_closed() {
        assert!(configuration(&PodSpec::default(), "main").is_err());
    }
    fn pod() -> Pod {
        serde_json::from_value(json!({
            "metadata":{"name":"pod","namespace":"tenant","uid":"pod-uid","annotations":{MODEL_DIGEST:"none"}},
            "spec":{"automountServiceAccountToken":false,"enableServiceLinks":false,"containers":[{"name":"main","image":"image:latest","args":["--model","one"]}]},
            "status":{"containerStatuses":[{"name":"main","image":"image:latest","imageID":format!("sha256:{}", "a".repeat(64)),"containerID":"containerd://id","ready":true,"restartCount":0}]}
        })).unwrap()
    }

    async fn resolve_test(
        pod: Pod,
        image: &str,
        immutable: bool,
        data: &str,
    ) -> Result<Fingerprint> {
        use http_body_util::Full;
        use hyper::{Request, Response, body::Bytes};
        let data = data.to_string();
        let service = tower::service_fn(move |request: Request<kube::client::Body>| {
            let data = data.clone();
            async move {
                assert_eq!(
                    request.uri().path(),
                    "/api/v1/namespaces/tenant/configmaps/settings"
                );
                Ok::<_, std::io::Error>(Response::new(Full::new(Bytes::from(serde_json::to_vec(&json!({
                    "apiVersion":"v1","kind":"ConfigMap","metadata":{"uid":"config-uid"},"immutable":immutable,"data":{"setting":data}
                })).unwrap()))))
            }
        });
        let client = kube::Client::new(service, "default");
        let sandbox = Sandbox {
            id: "sandbox".into(),
            uid: "pod-uid".into(),
            namespace: "tenant".into(),
            name: "pod".into(),
            labels: Default::default(),
            annotations: Default::default(),
        };
        resolve(
            &client,
            &sandbox,
            "main",
            42,
            pod,
            ContainerIdentity {
                id: "id".into(),
                pid: 42,
                image: image.into(),
            },
            None,
        )
        .await
    }

    #[tokio::test]
    async fn resolved_images_configuration_and_declared_models_bind_reuse() {
        let image = format!("sha256:{}", "a".repeat(64));
        let original = resolve_test(pod(), &image, true, "one").await.unwrap();
        assert!(original.valid());
        let mut moved = pod();
        moved.spec.as_mut().unwrap().node_name = Some("another-node".into());
        assert_eq!(
            original,
            resolve_test(moved, &image, true, "one").await.unwrap()
        );
        let mut missing = pod();
        missing.metadata.annotations = None;
        assert!(resolve_test(missing, &image, true, "one").await.is_err());
        let mut changed = pod();
        changed.spec.as_mut().unwrap().containers[0].args = Some(vec!["--different".into()]);
        assert_ne!(
            original,
            resolve_test(changed, &image, true, "one").await.unwrap()
        );
        let other_image = format!("sha256:{}", "b".repeat(64));
        assert_ne!(
            original,
            resolve_test(pod(), &other_image, true, "one")
                .await
                .unwrap()
        );
        let mut changed = pod();
        changed
            .metadata
            .annotations
            .as_mut()
            .unwrap()
            .insert(MODEL_DIGEST.into(), other_image);
        assert_ne!(
            original,
            resolve_test(changed, &image, true, "one").await.unwrap()
        );
        let mut replaced = pod();
        replaced.metadata.uid = Some("replacement".into());
        assert!(resolve_test(replaced, &image, true, "one").await.is_err());
        let mut restarted = pod();
        restarted
            .status
            .as_mut()
            .unwrap()
            .container_statuses
            .as_mut()
            .unwrap()[0]
            .container_id = Some("containerd://new".into());
        assert!(resolve_test(restarted, &image, true, "one").await.is_err());
    }

    #[tokio::test]
    async fn immutable_configuration_contents_are_hashed_and_mutable_inputs_are_refused() {
        let image = format!("sha256:{}", "a".repeat(64));
        let mut pod = pod();
        pod.spec.as_mut().unwrap().containers[0].env_from =
            Some(serde_json::from_value(json!([{"configMapRef":{"name":"settings"}}])).unwrap());
        let first = resolve_test(pod.clone(), &image, true, "one")
            .await
            .unwrap();
        let changed = resolve_test(pod.clone(), &image, true, "two")
            .await
            .unwrap();
        assert_ne!(first.configuration, changed.configuration);
        assert!(
            resolve_test(pod, &image, false, "one")
                .await
                .unwrap_err()
                .to_string()
                .contains("must be immutable")
        );
    }
    fn identity_pod() -> Pod {
        let mut value = serde_json::to_value(pod()).unwrap();
        value["metadata"]["annotations"][RUNTIME_IDENTITY] = json!("identity");
        value["spec"]["volumes"] = json!([{"name":"identity", "downwardAPI": {"defaultMode":420, "items":[
            {"path":"name", "fieldRef":{"apiVersion":"v1", "fieldPath":"metadata.name"}},
            {"path":"namespace", "fieldRef":{"apiVersion":"v1", "fieldPath":"metadata.namespace"}},
            {"path":"uid", "fieldRef":{"apiVersion":"v1", "fieldPath":"metadata.uid"}}
        ]}}]);
        value["spec"]["containers"][0]["volumeMounts"] =
            json!([{"name":"identity", "mountPath":"/run/snapshotd/podinfo", "readOnly":true}]);
        serde_json::from_value(value).unwrap()
    }

    #[tokio::test]
    async fn runtime_identity_is_opt_in_and_other_dynamic_inputs_still_fail_closed() {
        let image = format!("sha256:{}", "a".repeat(64));
        let good = identity_pod();
        assert!(
            resolve_test(good.clone(), &image, true, "one")
                .await
                .unwrap()
                .valid()
        );
        let mut missing = good.clone();
        missing
            .metadata
            .annotations
            .as_mut()
            .unwrap()
            .remove(RUNTIME_IDENTITY);
        assert!(resolve_test(missing, &image, true, "one").await.is_err());
        for (pointer, replacement) in [
            (
                "/spec/volumes/0/downwardAPI/items/0/fieldRef/fieldPath",
                json!("metadata.labels"),
            ),
            ("/spec/volumes/0/downwardAPI/items/0/path", json!("../name")),
            ("/spec/volumes/0/downwardAPI/defaultMode", json!(511)),
            ("/spec/containers/0/volumeMounts/0/readOnly", json!(false)),
            (
                "/spec/containers/0/volumeMounts/0/mountPath",
                json!("/model"),
            ),
        ] {
            let mut value = serde_json::to_value(&good).unwrap();
            *value.pointer_mut(pointer).unwrap() = replacement;
            assert!(
                resolve_test(serde_json::from_value(value).unwrap(), &image, true, "one")
                    .await
                    .is_err(),
                "accepted {pointer}"
            );
        }
        for extra in [
            json!({"subPath":"name"}),
            json!({"subPathExpr":"$(POD_NAME)"}),
        ] {
            let mut value = serde_json::to_value(&good).unwrap();
            value["spec"]["containers"][0]["volumeMounts"][0]
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            assert!(
                resolve_test(serde_json::from_value(value).unwrap(), &image, true, "one")
                    .await
                    .is_err()
            );
        }
        let mut dynamic_env = good;
        dynamic_env.spec.as_mut().unwrap().containers[0].env = Some(
            serde_json::from_value(json!([
                {"name":"POD_NAME", "valueFrom":{"fieldRef":{"fieldPath":"metadata.name"}}}
            ]))
            .unwrap(),
        );
        assert!(
            resolve_test(dynamic_env, &image, true, "one")
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn external_models_require_a_digest_and_a_read_only_mount() {
        let image = format!("sha256:{}", "a".repeat(64));
        let mut pod = pod();
        pod.spec.as_mut().unwrap().volumes = Some(
            serde_json::from_value(
                json!([{"name":"model","persistentVolumeClaim":{"claimName":"weights"}}]),
            )
            .unwrap(),
        );
        pod.spec.as_mut().unwrap().containers[0].volume_mounts =
            Some(serde_json::from_value(json!([{"name":"model","mountPath":"/models"}])).unwrap());
        assert!(
            resolve_test(pod.clone(), &image, true, "one")
                .await
                .unwrap_err()
                .to_string()
                .contains("require a model content digest")
        );
        pod.metadata
            .annotations
            .as_mut()
            .unwrap()
            .insert(MODEL_DIGEST.into(), image.clone());
        assert!(
            resolve_test(pod.clone(), &image, true, "one")
                .await
                .unwrap_err()
                .to_string()
                .contains("must be read-only")
        );
        pod.spec.as_mut().unwrap().containers[0]
            .volume_mounts
            .as_mut()
            .unwrap()[0]
            .read_only = Some(true);
        assert!(
            resolve_test(pod, &image, true, "one")
                .await
                .unwrap()
                .valid()
        );
    }
    fn status_client(
        replies: Vec<Pod>,
    ) -> (kube::Client, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use http_body_util::Full;
        use hyper::{Request, Response, body::Bytes};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let service = tower::service_fn(move |request: Request<kube::client::Body>| {
            assert_eq!(request.uri().path(), "/api/v1/namespaces/tenant/pods/pod");
            let index = counter
                .fetch_add(1, Ordering::SeqCst)
                .min(replies.len() - 1);
            let reply = serde_json::to_vec(&replies[index]).unwrap();
            async move { Ok::<_, std::io::Error>(Response::new(Full::new(Bytes::from(reply)))) }
        });
        (kube::Client::new(service, "default"), calls)
    }

    fn sandbox() -> Sandbox {
        Sandbox {
            id: "sandbox".into(),
            uid: "pod-uid".into(),
            namespace: "tenant".into(),
            name: "pod".into(),
            labels: Default::default(),
            annotations: Default::default(),
        }
    }

    #[tokio::test]
    async fn api_status_can_lag_the_running_container_but_must_eventually_match() {
        let mut absent = pod();
        absent.status = None;
        let mut stale = pod();
        stale
            .status
            .as_mut()
            .unwrap()
            .container_statuses
            .as_mut()
            .unwrap()[0]
            .container_id = Some("containerd://old".into());
        let (client, calls) = status_client(vec![absent, stale, pod()]);
        let found =
            await_container_status(&client, &sandbox(), "main", "id", Duration::from_secs(3))
                .await
                .unwrap();
        assert_eq!(found, pod());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn waiting_for_api_status_never_accepts_a_replaced_or_unmatched_container() {
        let (client, _) = status_client(vec![pod()]);
        let error = await_container_status(
            &client,
            &sandbox(),
            "main",
            "different",
            Duration::from_millis(20),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("deadline"));
        let mut replaced = pod();
        replaced.metadata.uid = Some("replacement".into());
        let (client, calls) = status_client(vec![replaced, pod()]);
        let error =
            await_container_status(&client, &sandbox(), "main", "id", Duration::from_secs(1))
                .await
                .unwrap_err();
        assert!(error.to_string().contains("pod changed"));
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
