<img src="docs/static/img/logo.svg" alt="" width="140">

# snapshotd

`snapshotd` is a node daemon that cuts vLLM scale-out time by restoring new replicas from a CRIU
checkpoint instead of cold booting them. It works with a plain Kubernetes `Deployment` or KServe's
`LLMInferenceService`, with **no controller, no webhook, and no custom resources**.

**Docs: <https://wseaton.github.io/snapshotd/>**

## What it orchestrates

One privileged `snapshotd` DaemonSet pod per GPU node handles the entire checkpoint/restore
lifecycle while workload pods stay unprivileged:

1. **Pod discovery & readiness** — Watches labelled pods on its node through **CRI** (containerd or
   CRI-O), reads their allocated GPUs from kubelet **PodResources**, and coordinates an
   unprivileged **`snapshotd-shim`** (PID 1 in the workload container) over `shim.sock` to hold
   startup and flip the readiness probe once restored.
2. **vLLM quiesce & weight release** — Drives vLLM's `/checkpoint/prepare` and `/checkpoint/restore`
   endpoints (over HTTP `:8000` or Rust-frontend gRPC `:50051`) to drain requests and drop the KV
   cache and weights before dumping, then reload them after restore.
3. **GPU & process checkpoint/restore** — Calls the NVIDIA driver's `cuCheckpointProcess*` API in
   parallel across every PID (remapping onto the new pod's GPUs), invokes **cuInterpose** when
   processes share GPU memory, and runs **CRIU** inside the pod's namespaces and cgroup (remapping
   loopback/pod-IP sockets and restoring SELinux labels).
4. **Encrypted peer transfer** — When a node has no local checkpoint for a revision, `snapshotd`
   queries peer daemons in parallel, picks the nearest holder by Kueue topology labels, exchanges a
   per-transfer 256-bit key over **TLS 1.3 + ML-KEM hybrid PQ** (`kube-rbac-proxy` + ServiceAccount
   RBAC), and pulls chunks over **NIXL/UCX RDMA** encrypted with **FIPS 140-3 AES-256-GCM**.
5. **Safety & verification** — Validates NVIDIA driver, GPU model, CPU flags, and tool SHA-256
   digests before restoring, serializes captures/pulls per revision, and condemns broken checkpoints
   after consecutive restore failures so pods always fall back cleanly to cold boot.

![snapshotd architecture](docs/static/img/architecture.svg)

## Plug into an existing vLLM Deployment

Install the DaemonSet once per cluster:

```bash
kubectl apply -k deploy/snapshotd/node              # Kubernetes (cert-manager)
kubectl apply -k deploy/snapshotd/node-openshift    # OpenShift (CRI-O, SCC, service CA)
```

Then opt any vLLM `Deployment` in with **four additions** (workload pods stay unprivileged):

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: qwen3-8b
spec:
  template:
    metadata:
      labels:
        snapshot.llm-d.ai/workload: qwen3-8b        # 1. Opt in (revisions key off pod-template-hash)
      annotations:
        snapshot.llm-d.ai/control: http             #    Use "http" for stock Python vLLM (default: grpc)
    spec:
      initContainers:
        - name: snapshot-tools                      # 2. Copy static shim + io_uring launcher
          image: ghcr.io/wseaton/snapshotd/snapshotd
          command: [cp, /opt/snapshotd/bin/snapshotd-shim, /opt/snapshotd/exp/noiouring.py, /snapshot-tools/]
          volumeMounts:
            - { name: snapshot-tools, mountPath: /snapshot-tools }
      containers:
        - name: main
          image: vllm/vllm-openai:latest
          command:                                  # 3. Wrap vllm serve with snapshotd-shim
            - /snapshot-tools/snapshotd-shim
            - --
            - python3
            - /snapshot-tools/noiouring.py
            - vllm
            - serve
            - /models/Qwen3-8B
            - --enable-sleep-mode
            - --host=0.0.0.0
            - --port=8000
          ports:
            - { name: http, containerPort: 8000 }
            - { name: ready, containerPort: 8001 }
          readinessProbe:                           # 4. Point readiness at the shim's port
            tcpSocket: { port: ready }
            periodSeconds: 2
          volumeMounts:
            - { name: snapshot-tools, mountPath: /snapshot-tools }
            - { name: snapshot-run, mountPath: /run/snapshotd }
            - { name: models, mountPath: /models }
      volumes:
        - { name: snapshot-tools, emptyDir: {} }
        - { name: snapshot-run, emptyDir: {} }
        - { name: models, persistentVolumeClaim: { claimName: models } }
```

On **KServe `LLMInferenceService`**, apply `deploy/snapshotd/kserve/config-layer` once and opt a
service in with a single `baseRefs` entry:

```yaml
spec:
  baseRefs:
    - name: snapshotd
```

Full examples (including weight release, prefill/decode, and `DisaggregatedSet`):
[`deploy/snapshotd`](deploy/snapshotd) and [Running the daemon](https://wseaton.github.io/snapshotd/running/).

## Measured performance

Under `snapshotd node` with InfiniBand peer pulls (`Qwen3-8B`, TP=1 on H200, 5.7 GB checkpoint
transferred at 20.8 Gbit/s):

![Seconds to bring up a Qwen3-8B TP=1 replica under snapshotd](docs/static/img/daemon-bringup.svg)

The fastest bench path leaves weights out of the checkpoint and pulls them on restore from a serving
replica over InfiniBand through [ModelExpress](https://github.com/ai-dynamo/modelexpress), streaming
the checkpoint to the target node's RAM during the dump:

![Seconds until a DeepSeek-V4.1-Flash replica serves on 8 GPUs](docs/static/img/headline.svg)

| Workload | Cold boot | Restore |
| --- | --- | --- |
| DeepSeek-V4.1-Flash, TP=8 + EP, two nodes, weights from a serving replica | 104.7 s | 20.5 s |
| The same, weights from the model volume | 166.1 s | 42.9 to 101.5 s |
| gpt-oss-120b, TP=4, two nodes, 106 GB checkpoint | 72.5 s | 17.2 to 18.6 s |
| Qwen3-8B, TP=4, one node, onto other GPUs | 48.8 s | 8.0 s |
| Qwen3-8B, TP=1, `snapshotd node`, same node / cross-node IB peer pull | 49.1 s | 5.0 s / 10.1 s |

Setup and every other number: [benchmarks](https://wseaton.github.io/snapshotd/benchmarks/) and
[validated configurations](https://wseaton.github.io/snapshotd/validated/).

## Security, encryption and overhead

Checkpoints contain live process memory (credentials, tokens, heap/stack state — tampering with a
checkpoint means code execution in restored pods). Both transit and node-local storage are encrypted
and authenticated by default using system OpenSSL on UBI 10 (OpenSSL 3.5+, FIPS 140-3 compatible),
and both are opt-out:

- **In transit (`--peer-encrypt=true`, default):** Control plane and per-transfer 256-bit key
  exchange run over **TLS 1.3** (`TLS_AES_256_GCM_SHA384`) preferring FIPS-approved ML-KEM hybrid
  key exchange (`SecP384r1MLKEM1024:SecP256r1MLKEM768`, plus `X25519MLKEM768` when OpenSSL FIPS
  mode is off), with ECDSA P-384 peer certificates and `kube-rbac-proxy` ServiceAccount RBAC. NIXL
  RDMA chunks are encrypted with FIPS 140-3 internal-IV **AES-256-GCM**. Protects against passive
  sniffing ("harvest now, decrypt later") and active tampering on unencrypted IB/RoCE fabrics.
- **At rest (`--store-encrypt=true`, default):** Sensitive files (`img/*`, `shm/*`, `server.log`)
  are sealed in 4 MiB AES-256-GCM frames with an ephemeral per-boot 256-bit key in memory (instant
  cryptographic erasure on reboot/restart), or a persistent key from `--store-key-file`. Protects
  against disk/PVC snapshot leakage and offline/shared-storage tampering (does not defend against
  live root on the same node, which can already read the running vLLM process).

Measured overhead across two H200 ConnectX-7 nodes (InfiniBand RDMA, `/run/snapshotd` backed by
`emptyDir: { medium: Memory }`) at 6.0 GB (8B-model class) and 68.7 GB (64 GiB, 70B+/DeepSeek
checkpoint class):

| Checkpoint | Mode | Flags | IB wire transfer | Peer pull total | Same-node restore |
| --- | --- | --- | --- | --- | --- |
| 6.0 GB (5.6 GiB) | In-transit only | `--store-encrypt=false` | 2.02 s (23.7 Gbit/s) | 2.05 s | 2.09 s (CRIU 2.08 s) |
| 6.0 GB (5.6 GiB) | Full (default) | `--store-encrypt=true` | 2.91 s (16.5 Gbit/s) | 7.98 s (+5.05 s seal) | 4.68 s (2.55 s decrypt + 2.13 s CRIU) |
| 68.7 GB (64.0 GiB) | In-transit only | `--store-encrypt=false` | 21.00 s (26.2 Gbit/s) | 21.04 s | 23.61 s (CRIU 23.60 s) |
| 68.7 GB (64.0 GiB) | Full (default) | `--store-encrypt=true` | 21.18 s (26.0 Gbit/s) | 53.97 s (+32.8 s seal) | 43.44 s (18.91 s decrypt + 24.52 s CRIU) |

On-the-fly store decryption during peer send adds almost nothing at scale (26.0 vs 26.2 Gbit/s on
68.7 GB), and capture sealing runs after the first replica is already serving (0 ms added to the
first pod). Parallel 4 MiB frame `unseal`/`seal` scales linearly with checkpoint size (~3.6 GB/s
decrypt, ~2.1 GB/s seal): ~2.6 s on a 6 GB restore vs ~18.9 s (+ 64 GiB scratch in `/run/snapshotd`)
on a 68.7 GB restore. On 70B+ checkpoints where nodes already use LUKS/dm-crypt NVMe, set
`--store-encrypt=false` (`SNAPSHOTD_STORE_ENCRYPT=false`) to skip the decrypt/seal copies;
`--peer-encrypt=false`, `--peer-tls-min-version=1.2`, and `--peer-tls-groups=...` are available for
trusted fabrics or legacy proxies.

## Repository layout

| Path | What it is |
| --- | --- |
| [`daemon/`](daemon/README.md) | `snapshotd` itself, and how to build it. |
| [`deploy/`](deploy/README.md) | Kustomize for the daemon, the bench pods and the Dynamo Snapshot path. |
| [`experiments/`](experiments/README.md) | Pod specs and scripts for every measurement, and how to rerun them. |
| [`images/`](images) | Dockerfiles for `snapshotd` (UBI 10), `snapshot-tools` (CRIU + cuInterpose) and `vllm-checkpoint`. |
| [`patches/`](patches/README.md) | Patches to vLLM, ModelExpress, Dynamo Snapshot and CRIU against the commits in [`upstream.tsv`](upstream.tsv). `./checkout.sh vllm` applies them to a clean clone in `src/`. |
| [`docs/`](docs) | The docs site, built with Zola (`zola --root docs serve`). |

## License

Licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option.

Files derived from other projects keep those projects' licenses: the patches under
[`patches/`](patches) (vLLM, ModelExpress and Dynamo Snapshot are Apache-2.0; CRIU is GPL-2.0),
`experiments/weights-file/vllm-overlay.diff`, the schemas under
[`daemon/proto/`](daemon/proto), `experiments/timeslice/orchestrator.yaml`, the Public Sans fonts
under `docs/static/fonts/` (OFL-1.1) and Mermaid under `docs/static/vendor/` (MIT).
