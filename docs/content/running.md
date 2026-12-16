+++
title = "Running the daemon"
weight = 10

[extra]
nav = "Running"
mermaid = true
+++

`snapshotd node` runs as a privileged DaemonSet. Workload pods stay unprivileged and run stock
vLLM. Manifests: [`deploy/snapshotd`](https://github.com/wseaton/snapshotd/tree/main/deploy/snapshotd).

{% mermaid() %}
flowchart LR
  subgraph A["Node A"]
    direction TB
    subgraph WA["Workload pod (unprivileged, stock vLLM image)"]
      SA["snapshotd-shim<br/>PID 1, readiness port"]
      VA["vLLM<br/>HTTP :8000, gRPC control :50051"]
    end
    DA["snapshotd pod<br/>DaemonSet, privileged, hostPID<br/>kube-rbac-proxy sidecar"]
    STA[("checkpoint store<br/>node data disk")]
    RA["CRI socket<br/>kubelet PodResources socket"]
    DA -- "shim.sock through /proc/PID/root" --> SA
    DA -- "checkpoint prepare / restore<br/>over gRPC or HTTP" --> VA
    DA -- "CUDA checkpoint by host PID<br/>CRIU in the pod's namespaces and cgroup" --> WA
    DA <--> STA
    DA --> RA
  end
  subgraph B["Node B"]
    direction TB
    DB["snapshotd pod"]
    STB[("checkpoint store")]
    WB["Workload pod"]
    DB --> WB
    DB <--> STB
  end
  DA <-- "pull through kube-rbac-proxy: TLS, ServiceAccount token<br/>encrypted chunks over NIXL" --> DB
  K["kubelet"] -- "TCP readiness probe" --> SA
  C["clients, through the Service"] --> VA
{% end %}

A workload pod differs from a plain vLLM Deployment in four places
([example](https://github.com/wseaton/snapshotd/tree/main/daemon/deploy/workload)):

- the label `snapshot.llm-d.ai/workload`
- an init container that copies `snapshotd-shim` and the `io_uring` launcher into an `emptyDir`
- the command wrapped in `snapshotd-shim --`
- probes on the shim's port

## Try it

```bash
kubectl apply -k deploy/snapshotd/node              # DaemonSet; needs cert-manager; set its store path
kubectl apply -k deploy/snapshotd/node-openshift    # the same for OpenShift
kubectl apply -k deploy/snapshotd/workload          # example Deployment, Qwen3-8B
kubectl apply -k deploy/snapshotd/kserve/qwen3-8b   # or as an LLMInferenceService
daemon/e2e/run.sh                                   # whole flow on kind, no GPU, stand-in server
daemon/e2e/peers.sh                                 # checkpoints between three kind workers
```

Both e2e scripts run in CI. The stand-in
([`stand_in.rs`](https://github.com/wseaton/snapshotd/blob/main/daemon/examples/stand_in.rs))
serves vLLM's checkpoint RPCs and HTTP routes and an instance ID drawn at start, which tells a
restore from a boot.

## Authorize a workload

The daemon verifies the pod UID and its controller chain through the Kubernetes API, then
asks a SubjectAccessReview whether the pod's ServiceAccount may `get` the namespaced
`checkpoints.snapshot.llm-d.ai` resource named after that workload. No CRD is required.
The daemon manifests grant identity lookup and review permissions, but grant no workload
checkpoint access by default. Without an explicit allow, or if the API cannot be reached within
10 seconds, the pod cold boots without reading or creating a checkpoint.

For example, explicitly authorize the example Deployment in `snapshot-bench`:

```yaml
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: snapshot-serve-checkpoints
  namespace: snapshot-bench
rules:
  - apiGroups: [snapshot.llm-d.ai]
    resources: [checkpoints]
    resourceNames: [snapshot-serve]
    verbs: [get]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: snapshot-serve-checkpoints
  namespace: snapshot-bench
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: snapshot-serve-checkpoints
subjects:
  - kind: ServiceAccount
    name: default
    namespace: snapshot-bench
```

Use a dedicated workload ServiceAccount in production. Restrict pod creation, ServiceAccount
selection, owner references and checkpoint opt-in through admission policy: a user who can run
arbitrary pods as an authorized ServiceAccount is inside that account's trust boundary.
The shipped `snapshotd-checkpoint-reader` ClusterRole can alternatively be bound within a
namespace when access to all its workloads is intentional.

Checkpoints record their source controller UID, ServiceAccount, namespace and complete revision.
All must match on restore, including after a peer pull. Unowned pods share only with the same
ServiceAccount and revision. Unknown controller kinds cold boot; the supported kinds are Pod,
ReplicaSet, StatefulSet, LeaderWorkerSet, Deployment, DaemonSet, Job, CronJob and DisaggregatedSet.

Checkpoints also carry a versioned workload fingerprint: the running container's resolved
SHA-256 image identity, init container image identities, container arguments/environment,
volume and security configuration, immutable configuration contents, and the declared model
digest. The daemon checks the API Pod UID and container ID against the CRI container and PID
before computing it. It waits up to ten seconds for kubelet to publish a new container ID,
then rechecks the running container to reject restarts during that wait. Tags alone never
establish image identity. A mismatch, missing fingerprint,
or unavailable input causes a cold boot; it does not overwrite another fingerprint's checkpoint.
Use a new rollout revision to capture changed inputs.

Checkpointable pod templates must set `automountServiceAccountToken: false` and
`enableServiceLinks: false`. Dynamic environment/downward-API projections and rotating tokens
are refused, except for the explicit runtime identity directory below. This release supports one application container per pod; init containers are
included in the fingerprint. ConfigMap and Secret references must resolve to objects with
`immutable: true`; their contents and UID are hashed, while raw values are never written to
the manifest. Bind `snapshotd-immutable-input-reader` in the workload namespace only if needed,
or grant `get` on specific ConfigMap/Secret names with a custom Role. The node's default role
does not grant Secret access.

ModelExpress can opt into fresh destination identity with the pod annotation
`snapshot.llm-d.ai/runtime-identity-volume: podinfo`. The named volume must be a
standalone `downwardAPI` volume containing exactly `name` → `metadata.name`,
`namespace` → `metadata.namespace`, and `uid` → `metadata.uid`, with default mode
`0644` or `0444`. Mount it once, read-only at `/run/snapshotd/podinfo`, without
`subPath` or `subPathExpr`; init containers must not consume it. Set the patched
ModelExpress client's `MX_POD_INFO_DIR=/run/snapshotd/podinfo`.

This opts the application into reopening these identity files after restore. The
kubelet supplies destination values; snapshotd does not archive their contents.
The complete projection and mount configuration remain fingerprinted. This exception
does not permit identity in environment variables, labels/annotations projections,
resource fields, or credentials. Applications that cache these values in memory
need a restore hook before using this option.

Set `snapshot.llm-d.ai/model-digest: sha256:<64 lowercase hex digits>` on the pod template to
the content digest of its model artifact, or `none` when there are no external model artifacts.
External artifact mounts must be read-only; raw block devices are refused. The daemon does
**not** hash model files or prove a PVC immutable. Publish content-addressed model artifacts,
keep them immutable for the pod/checkpoint lifetime, and use admission policy to enforce the
annotation and configuration immutability from creation. A read-only mount alone does not
prevent another writer from changing the backing storage. Models downloaded at runtime need
the same pinned artifact contract. Do not label a mutable model `none`.

**Upgrade:** old checkpoints without an attestation or valid fingerprint are refused. Drain the affected workload,
remove its old revision directory from each store, and restart its pods to capture a fresh image.
Controller-derived keys may differ from old workload labels, particularly for KServe.
Restart existing workload pods when upgrading so they receive the protected mounts.

Tools and images are mounted recursively read-only before workloads can see them. CRIU dump
inherits a directory descriptor opened by the daemon for writing staging files; restore uses
the read-only image mount. This requires Linux `mount_setattr` support (5.12+).

## Recovery and health

Each startup/checkpoint/restore operation gets a shim lease. `--operation-timeout-s`
(default 5400) bounds the full operation, including waiting for a revision or operation slot.
The shim independently expires the lease. If the daemon disconnects during startup or capture,
its `--daemon-wait-s` grace period (30 seconds by default) ends in a container restart.
A replacement daemon restarts an interrupted operation rather than guessing which process to resume.
Already-serving workloads keep serving when the daemon disconnects.

The shim accepts only a peer outside the workload PID namespace, and the daemon verifies that
its peer is the container init. Upgrade daemon and shim together and restart workload pods;
a legacy shim without the lease protocol cannot participate in a new capture/restore operation.

Shim RPCs time out after 10 seconds. Subcommands time out after 900 seconds and their process
groups are killed on timeout or task cancellation. Peer transfer control I/O and NIXL progress
have 60-second idle bounds, and a transfer has a 900-second overall bound. Kernel I/O and GPU
library calls cannot always be interrupted immediately; filesystem quotas and container restart
remain necessary safeguards.

The daemon revisits running sandboxes so container restarts are handled even when the sandbox
ID is unchanged. `/readyz` requires successful discovery within 60 seconds; `/healthz` fails if
reconciliation has not progressed for 120 seconds. API/runtime discovery failures remove readiness
without immediately failing liveness. Deployment manifests include startup, readiness and liveness
probes. Store scanning runs separately from reconciliation.

## gRPC or HTTP

The daemon drives vLLM's checkpoint lifecycle over one of two transports:

| Transport | Port | Served by |
| --- | --- | --- |
| `grpc` | `--control-port` (50051) | the Rust frontend's `Control` service, with `--grpc-port` |
| `http` | `--http-port` (8000) | `/checkpoint/prepare`, `/checkpoint/restore` and `/checkpoint/status` on the inference port, in the Python and the Rust frontend |

`--control-transport` (`SNAPSHOTD_CONTROL_TRANSPORT`, default `grpc`) sets it for the node. A pod
overrides it with the annotation `snapshot.llm-d.ai/control: http` or `grpc`
(`--control-annotation`), so one daemon serves pods of both frontends. A pod running vLLM's
default Python frontend has no gRPC port and needs `http`. A pod that names another value gets the
node's transport, with a warning in the daemon's log.

`--prepare-mode` (`wait`, `abort` or `keep`; default `wait`) is how vLLM drains in-flight requests
before a checkpoint, on either transport.

## What it does

For each pod on its node with the workload label:

1. Find the container's PID through CRI and its GPUs through the kubelet's PodResources API.
2. If the node holds a checkpoint for the pod's revision key (see below), restore it and tell the
   shim to report ready.
3. Otherwise let it cold boot, checkpoint it, restore it, publish the checkpoint, report ready.
4. On failure the container exits and cold boots. No second attempt. A checkpoint that
   `--condemn-after` (2) pods in a row fail to restore is removed, and the next pod pulls or
   captures another ([Limits](@/limits.md#what-an-orchestrator-still-has-to-add)).

It reads pods and their controllers, creates SubjectAccessReviews, and optionally reads its
own node's topology labels. It does not create workload controllers or custom resources.

## Revisions, roles and groups

A checkpoint is keyed by namespace, workload, role, group member and revision:

| Part | From | Default label |
| --- | --- | --- |
| workload | verified template controller name; `--label` for unowned pods | `snapshot.llm-d.ai/workload` remains the opt-in |
| role | `--role-label` | `disaggregatedset.x-k8s.io/role` |
| member, only in groups of more than one pod | `--member-label`, `--group-size-annotation` | `leaderworkerset.sigs.k8s.io/worker-index`, `.../size` |
| revision, first label present | `--revision-label` | `disaggregatedset.x-k8s.io/revision`, `leaderworkerset.sigs.k8s.io/template-revision-hash`, `pod-template-hash` |

A DisaggregatedSet's prefill and decode pods share one revision, so the role keeps their
checkpoints apart even under one workload label. Slices, LWS replica groups and DisaggregatedSet
subroles are interchangeable and share a checkpoint. A checkpoint never crosses a
DisaggregatedSet revision, which is the boundary the llm-d rollout screener pairs pods within.

Pods of a multi-pod group (data or expert parallel across nodes) hold different ranks and have to
be captured and restored together. The daemon does not do that yet; it cold boots them and logs
why. Example: [`deploy/snapshotd/disaggregatedset`](https://github.com/wseaton/snapshotd/tree/main/deploy/snapshotd/disaggregatedset).

## Checkpoints between nodes

With the [`peers`](https://github.com/wseaton/snapshotd/tree/main/daemon/deploy/components/peers)
component, a daemon without a revision's checkpoint asks the other daemons for it before letting
the pod cold boot.

{% mermaid() %}
sequenceDiagram
  participant A as snapshotd, node B (asks)
  participant P as kube-rbac-proxy, node A
  participant K as API server
  participant H as snapshotd, node A (holds)
  A->>P: TLS, checked against the peers' CA
  A->>P: GET /v1/checkpoints/ns/workload/hash, ServiceAccount token, Upgrade
  P->>K: TokenReview, SubjectAccessReview
  K-->>P: snapshotd may get that path
  P->>H: the request, on localhost
  H-->>A: 101, then a key made for this transfer
  H->>A: control messages, through the proxy
  H-->>A: chunks over NIXL (RDMA or TCP), each encrypted with the key
{% end %}

- Daemons listen on localhost. Peers reach them through kube-rbac-proxy over TLS 1.3
  (`TLS_AES_256_GCM_SHA384`), which checks a projected token (pod-bound, 10 minutes, audience
  `snapshotd-peers`) against the `snapshotd-peers` ClusterRole. The daemon independently reviews the token and requires `get` on
  `checkpoints/transfer.snapshot.llm-d.ai`, named after the workload in its namespace,
  before returning either metadata or checkpoint bytes. The URL grant alone is insufficient.
  Authentication/authorization outages fail closed. The proxy must preserve the
  `x-snapshotd-authorization` header; the daemon validates its bearer token directly.
- Peer TLS prefers FIPS-approved ML-KEM hybrid key exchange (`SecP384r1MLKEM1024`,
  `SecP256r1MLKEM768`, plus `X25519MLKEM768` when OpenSSL FIPS mode is off), falling back to
  `secp384r1`, and can be overridden with `--peer-tls-groups` (`SNAPSHOTD_PEER_TLS_GROUPS`).
- The asker verifies the proxy's ECDSA P-384 certificate against a cert-manager CA before sending
  its token.
- Chunks go over NIXL, not the proxy, encrypted with a per-transfer AES-256-GCM key using
  OpenSSL's FIPS 140-3 internal IV generation (`EVP_CTRL_AEAD_SET_IV_FIXED` +
  `EVP_CTRL_GCM_IV_GEN`). File, offset and length are authenticated as AAD. Set
  `--peer-encrypt=false` (`SNAPSHOTD_PEER_ENCRYPT=false`) on both peers to disable chunk
  encryption over trusted fabrics, or `--peer-tls-min-version=1.2` for legacy proxies.
- Node-local checkpoints are encrypted at rest by default (`--store-encrypt=true`, AES-256-GCM with
  FIPS 140-3 internal IV generation) using an ephemeral per-boot 256-bit key in memory, or a
  persistent 32-byte/64-hex key from `--store-key-file` (`SNAPSHOTD_STORE_KEY_FILE`). Set
  `--store-encrypt=false` (`SNAPSHOTD_STORE_ENCRYPT=false`) to store plaintext (for example on
  LUKS-encrypted NVMe when restoring 70B+ checkpoints). Across two H200 ConnectX-7 nodes with
  `/run/snapshotd` on `emptyDir: { medium: Memory }`: at 6.0 GB, in-transit only ran at 23.7 Gbit/s
  (2.05 s pull, 2.09 s same-node restore) vs full encryption at 16.5 Gbit/s (7.98 s pull incl. seal,
  4.68 s restore incl. 2.55 s decrypt); at 68.7 GB (64 GiB), in-transit only ran at 26.2 Gbit/s
  (21.04 s pull, 23.61 s restore) vs full encryption at 26.0 Gbit/s (53.97 s pull incl. 32.8 s seal,
  43.44 s restore incl. 18.91 s decrypt).
- A node pulls or captures a revision once; pods of the same revision starting together wait on
  that pull or capture instead of duplicating work.
- Each daemon prewarms `--transfer-lanes` (default 2) RDMA lanes at startup and auto-selects active
  InfiniBand ports in `UCX_NET_DEVICES` when unset (`--auto-ib-devices`, default on). A daemon with
  no free lane answers busy; two daemons refusing each other back off by address. Peer pulls write
  through a tmpfs fast path when the store is RAM-backed.

Bind the unbound `snapshotd-checkpoint-transfer` ClusterRole using a **RoleBinding in each
workload namespace** to the daemon ServiceAccount (`snapshotd/snapshotd`). For narrower access,
use a Role with `resources: ["checkpoints/transfer"]`, `verbs: ["get"]` and
`resourceNames: ["<workload>"]`. No namespace transfer grants ship in the production overlays.
The receiver still checks workload identity and fingerprints before publishing a transferred
checkpoint. Legacy or unbound manifests are not advertised or sent.

### Choosing a peer

The asker queries every peer behind the headless Service at once (`GET` on the checkpoint path:
held, free lanes, location) and tries the nearest holder first. Nearness uses Kueue `Topology`
levels, widest first:

```text
--topology-levels   ib.coreweave.cloud/superpod, ib.coreweave.cloud/leafgroup, kubernetes.io/hostname
gf49e9c             0                            11                            gf49e9c
gf41fb2             0                            11                            gf41fb2     2 levels shared with gf49e9c
gf4334a             0                            391                           gf4334a     1 level shared
```

Among equally near holders, one with a free lane goes first. What it does not do yet is on
[Open](@/open.md#peer-selection).

## Store classes

Encrypted restores need a temporary plaintext copy of the complete checkpoint.
By default it lives on the workload's `/run/snapshotd/work` filesystem. For large
models, set `--restore-scratch-dir=/restore-scratch` and mount a dedicated data-disk
directory at that path in the daemon. Create the parent first, owned by the daemon
and not writable by other users. Each restore gets a unique mode-0700 directory,
injected read-only into the workload and removed after completion or failure.
Cleanup waits for a running decrypt worker even if its async caller is cancelled.

Set `--restore-scratch-min-free-gib` to retain filesystem headroom (default `0`).
The preflight checks checkpoint size plus that headroom. Size scratch for concurrent
restores as well as the encrypted store: scratch is outside store-class quotas,
and a free-space preflight is not a concurrent reservation or filesystem quota.
After an unclean daemon/node exit, private `plain-*` directories may remain; remove
them only when no restore is active. Do not place large plaintext scratch copies
on a small kubelet root disk or memory-backed volume.

A pod names a class with the annotation `snapshot.llm-d.ai/class` (default `default`). It is part
of the template, so part of the revision. A class the node lacks means cold boot, no checkpoint.

`default` comes from `--store-dir`, `--min-free-gib`, `--store-limit-gib`,
`--namespace-limit-gib` and `--retain-hours`. Others come from the JSON file in
`SNAPSHOTD_CLASSES_FILE`:

```json
{
  "shared": {"dir": "/stores/shared", "min_free_gib": 100, "store_limit_gib": 2048, "namespace_limit_gib": 500, "retain_hours": 168}
}
```

- `dir`: where revisions go. Mount a PVC on the DaemonSet for any StorageClass.
- `min_free_gib`: minimum free space required on the filesystem (CLI default `256`, JSON default `0`).
- `store_limit_gib`: total GiB cap across all namespaces in the class (`0` for unlimited; default `0`).
- `namespace_limit_gib`: per-namespace GiB cap including in-flight reservations (CLI default `512`, `0` for unlimited).
- `retain_hours`: remove a revision no pod has started for this long (CLI default `168`, `0` for unlimited).

When a capture, peer pull, publish, or periodic sweep would exceed `namespace_limit_gib`,
`store_limit_gib`, or `min_free_gib`, `snapshotd` evicts least-recently-used revisions (skipping
any revision with an active `incoming-*` staging directory) until the limit is met. If the new
checkpoint still cannot fit (for example, a single image larger than its quota, or an oversized
`/dev/shm` copy), the checkpoint is refused or dropped and the pod cold-boots cleanly.

`--max-checkpoint-gib` (default 64) is reserved before each capture or peer pull. Set it to an
upper bound appropriate for your workload and namespace quota. Concurrent operations share a
reservation ledger, including classes on the same filesystem. If a reservation cannot fit, the
workload cold boots. `--max-operations` (default 2) bounds simultaneous node capture/restore work.
Incoming peers must declare file sizes within the reservation; chunks cannot exceed those sizes.
Capture directories are checked every second and before publication. These checks can overshoot
between polls: use filesystem/project quotas for a hard disk limit.

Retention skips checkpoints used by a capture, restore or outgoing transfer. At startup, the
daemon removes abandoned `incoming-*`, `stale-*` and `condemning-*` directories. Store roots are
mode 0700. Class directories must not overlap, and each directory has one daemon owner enforced
by a filesystem lock. For a shared PVC, give each node a separate directory and use peer transfers;
concurrent writers to the same class directory are now refused.

## Metrics and probes

Prometheus at `:9090/metrics` (`SNAPSHOTD_METRICS_LISTEN`), along with `/healthz` and `/readyz`
(`/readyz` returns 200 once peer RDMA lanes finish warming). Stores are scanned and swept every
`SNAPSHOTD_SWEEP_S` seconds (600).

| Metric | Labels | Counts |
| --- | --- | --- |
| `snapshotd_pods_total` | `namespace`, `workload`, `how` | Pods brought up: `restore`, `capture`, `cold_boot`, `started_earlier` |
| `snapshotd_pod_failures_total` | `namespace`, `workload` | Failed attempts |
| `snapshotd_in_flight_pods` | `state` | Pods currently in a bring-up phase on this node |
| `snapshotd_condemned_images_total` | `namespace`, `workload` | Checkpoints removed after pods failed to restore them in a row |
| `snapshotd_abandoned_revisions_total` | `namespace`, `workload` | Revisions whose captures stopped after a recapture was condemned |
| `snapshotd_step_seconds` | `step` | `cold_boot`, `checkpoint`, `restore`, `pull` |
| `snapshotd_phase_seconds`, `snapshotd_phase_failures_total` | `phase` | Duration and failures of each checkpoint or restore sub-phase |
| `snapshotd_peer_transfer_bytes_total`, `snapshotd_peer_transfers_total` | `direction` (`outcome`) | Peer checkpoint bytes and transfers sent or received |
| `snapshotd_peer_lanes_busy`, `snapshotd_peer_lanes_total` | | Peer RDMA transfer lanes in use and configured |
| `snapshotd_peer_lane_init_seconds` | | Time to initialize and register a peer RDMA lane |
| `snapshotd_store_bytes`, `snapshotd_store_revisions` | `class`, `namespace`, `workload` | What a class holds |
| `snapshotd_store_free_bytes`, `snapshotd_store_limit_bytes`, `snapshotd_store_namespace_limit_bytes` | `class` | Free space and configured byte caps (`0` when unlimited) |
| `snapshotd_swept_revisions_total`, `snapshotd_swept_bytes_total` | `class` | Removed past retention |
| `snapshotd_evicted_revisions_total`, `snapshotd_evicted_bytes_total` | `class`, `reason` | Evicted by LRU (`namespace_quota`, `store_quota`, `low_space`) |
| `snapshotd_quota_refusals_total` | `class`, `namespace` | Checkpoints refused or dropped because quota could not be met |
| `snapshotd_timeslice_operations_total` | `action`, `outcome` | [Time-slicing](@/timeslicing.md) operations |
| `snapshotd_timeslice_operation_seconds` | `action` | Their duration |

Every `snapshotd node` flag also reads from `SNAPSHOTD_<FLAG>`; `snapshotd node --help` lists them.

## OpenShift

[`deploy/snapshotd/node-openshift`](https://github.com/wseaton/snapshotd/tree/main/deploy/snapshotd/node-openshift)
swaps four things: the CRI-O socket, the `nvidia` runtime class, a binding to the `privileged` SCC,
and the service CA in place of cert-manager.

SELinux needed two fixes:

- CRIU's work directory and log live in the pod's `/run/snapshotd/work`, because `container_t`
  cannot append to the node store (`container_var_lib_t`).
- [`patches/criu`](https://github.com/wseaton/snapshotd/tree/main/patches/criu) makes CRIU decide
  SELinux from its own label (a pod's mount namespace has no selinuxfs), and the daemon passes the
  pod's context to `criu restore`. Without it the restored server stays `spc_t` and the shim
  cannot signal it.

Not yet applied to a cluster: the overlay's own SCC binding and peers with a service CA
certificate.

## KServe

[`deploy/snapshotd/kserve/config-layer`](https://github.com/wseaton/snapshotd/tree/main/deploy/snapshotd/kserve)
is an `LLMInferenceServiceConfig`. A service opts in with `baseRefs: [{name: snapshotd}]`. The
layer:

- labels the pods with the workload label
- adds the shim init container and wraps `vllm serve` (Rust frontend, gRPC control port, sleep
  mode, released weights)
- points every probe at the shim's port
- runs the server as non-root with `/run/snapshotd` as an `emptyDir`, and keeps caches and `HOME`
  in `/dev/shm`, which travels with the checkpoint

Not covered: TLS between gateway and vLLM, multi-node services (multi-pod groups cold boot until
coordinated group capture/restore is implemented), and the endpoint picker's connections to a pod
being checkpointed.

## Prefill and decode

Needs the NIXL connector with [vllm#64371](https://github.com/vllm-project/vllm/pull/64371),
carried as `patches/vllm/0002`. Examples:
[`workload-pd`](https://github.com/wseaton/snapshotd/tree/main/deploy/snapshotd/workload-pd) and
[`kserve/qwen3-8b-pd`](https://github.com/wseaton/snapshotd/tree/main/deploy/snapshotd/kserve/qwen3-8b-pd).

- The server runs with `--checkpoint-prepare-on-startup`, since a NIXL connector can be
  checkpointed only before its agent starts. Every replica, the first included, serves only after
  a restore.
- A restored replica gets a new KV engine id and side-channel address, so
  `VLLM_NIXL_SIDE_CHANNEL_HOST` must be the pod IP, not a name.

All runs so far used `UCX_TLS=tcp,cuda_copy`, so they say nothing about disaggregation cost.

### Disk-backed compilation caches

Use a disk-backed `emptyDir` at `/var/cache/vllm` for vLLM, Triton, CUDA,
FlashInfer and other compilation caches. Set the node daemon's
`--cache-dir=/var/cache/vllm` (`SNAPSHOTD_CACHE_DIR`) to preserve that mount.
The mount must be writable, use the entire emptyDir, have no aliases or nested
mounts, and not be shared with a running sidecar. PVCs and host paths remain
ineligible for writable cache preservation.

After CRIU stops the source, snapshotd archives the cache within the checkpoint
byte budget. Before CRIU restore, it replaces the destination cache from that
archive, retaining file ownership, modes, timestamps, symlinks and empty
directories. The archive is encrypted with the checkpoint and transferred with
it to peers. The configured cache path participates in the immutable workload
fingerprint; checkpoints made without it cannot silently satisfy cache-enabled
restores. GNU tar is included in daemon images.

Keep `/dev/shm` for actual shared memory, including CPU KV tiers. Compilation
caches do not need tmpfs or a persistent volume for checkpoint-based reuse.

### Non-root runtime files

Shared-memory files and the server log are saved in an encrypted `runtime.tar`
archive. This retains file ownership, permissions, timestamps, links and the
sticky mode of `/dev/shm` through encryption and peer transfer. Restoring the log
replaces its inode before CRIU reopens descriptors; it does not use `O_CREAT` on
another UID's existing file in a sticky directory. The runtime archive format is
part of the workload fingerprint, so older file-only checkpoints are recaptured.
The CPU E2E workload runs as UID/GID 2000 and checks both source and replacement
restore, writable shared memory, and log ownership.
