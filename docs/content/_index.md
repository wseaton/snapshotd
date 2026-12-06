+++
sort_by = "weight"
+++

`snapshotd` is a node daemon that brings a vLLM replica up by restoring it from a CRIU checkpoint
instead of cold booting it. The first replica of a revision cold boots and is checkpointed; later
replicas restore from that checkpoint on the same node or pull it from a peer over InfiniBand or
TCP. It works with a plain `Deployment` or a KServe `LLMInferenceService`, with **no controller,
no webhook, and no custom resources**.

## What it orchestrates

One privileged `snapshotd` DaemonSet pod per GPU node coordinates everything while workload pods
stay unprivileged:

- **Pod discovery & shim control** — Watches labelled pods through **CRI** (containerd or CRI-O),
  reads their allocated GPUs from kubelet **PodResources**, and drives an unprivileged
  **`snapshotd-shim`** (PID 1 in the workload container) over `shim.sock` to hold startup and flip
  the readiness probe once restored.
- **vLLM checkpoint lifecycle** — Calls vLLM's `/checkpoint/prepare` and `/checkpoint/restore`
  (HTTP `:8000` or Rust-frontend gRPC `:50051`) to drain traffic, drop KV cache and weights before
  dumping, and reload them on restore.
- **CUDA + CRIU restore with GPU remap** — Runs `cuCheckpointProcess*` in parallel across every PID,
  invokes **cuInterpose** when processes share GPU memory, and runs **CRIU** inside the pod's
  namespaces and cgroup with GPU remapping, pod-IP socket remapping, and SELinux label restoration.
- **Post-quantum, FIPS-compatible peer transfer** — Queries peers in parallel, picks the nearest
  holder by Kueue topology labels, negotiates a per-transfer 256-bit key over **TLS 1.3 + ML-KEM
  hybrid key exchange** (`kube-rbac-proxy` + ServiceAccount RBAC), and streams chunks over
  **NIXL/UCX RDMA** encrypted with **FIPS 140-3 AES-256-GCM**.
- **Environment verification & self-healing** — Checks driver, GPU model, CPU flags and tool
  digests before restoring, serializes captures/pulls per revision, and condemns broken checkpoints
  after consecutive restore failures.

![How snapshotd orchestrates capture, peer transfer, and restore](img/architecture.svg)

## Plug into an existing vLLM Deployment

Install the DaemonSet once per cluster (`deploy/snapshotd/node` or `deploy/snapshotd/node-openshift`),
then add four pieces to a vLLM `Deployment` (full manifest: [Running](@/running.md)):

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
        snapshot.llm-d.ai/control: http             #    "http" for stock Python vLLM (default: grpc)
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

On KServe `LLMInferenceService`, apply `deploy/snapshotd/kserve/config-layer` once and opt a service
in with `baseRefs: [{name: snapshotd}]`.

## Results

Under `snapshotd node` with InfiniBand peer pulls (`Qwen3-8B`, TP=1 on H200, 5.7 GB checkpoint at
20.8 Gbit/s):

![Seconds to bring up a Qwen3-8B TP=1 replica under snapshotd](img/daemon-bringup.svg)

And on the two-node bench path with ModelExpress peer weights (`DeepSeek-V4.1-Flash`, TP=8 + EP on
8 H200s; NVIDIA's figure is on different hardware — [comparison](@/comparison.md)):

![Seconds until a DeepSeek-V4.1-Flash replica serves on 8 GPUs](img/headline.svg)

| Workload | Cold boot | Restore |
| --- | --- | --- |
| DeepSeek-V4.1-Flash, TP=8 + EP, two nodes, weights from a serving replica | 104.7 s | 20.5 s |
| The same, weights from the model volume | 166.1 s | 42.9 to 101.5 s |
| gpt-oss-120b, TP=4, two nodes, 106 GB checkpoint | 72.5 s | 17.2 to 18.6 s |
| Qwen3-8B, TP=4, one node, onto other GPUs | 48.8 s | 8.0 s |
| Qwen3-8B, TP=1, `snapshotd node`, same node / cross-node IB peer pull | 49.1 s | 5.0 s / 10.1 s |

Capture to a complete image on the second node: 25.5 s for DeepSeek (74 GB), 33.0 s for
gpt-oss-120b (106 GB). Every number, with setup: [benchmarks](@/benchmarks.md).

## Status

The patches sit on vLLM main (nightly `f2f9edca`). On that stack, restores onto other GPUs give
identical output for expert parallel at DP=2 and TP=2, CPU KV offload with and without `async_init`,
a draft model for speculative decoding, encoder CUDA graphs, and gpt-oss-120b with its weights
released. Prefill and decode under an LWS `DisaggregatedSet` restore per role, across nodes and
across a revision change, with every request answered right.
[Validated configurations](@/validated.md) lists every run and what main is not validated on yet.
