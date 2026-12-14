# End-to-end checks

Run the local suites with Docker, kind, kubectl and jq:

```sh
bash daemon/e2e/run.sh
bash daemon/e2e/disaggregated.sh
bash daemon/e2e/peers.sh
```

Each creates and removes a disposable kind cluster. `KEEP=1` retains it for diagnosis.
`SKIP_BUILD=1` reuses the existing local test image; use it only when that image already
contains the current Rust code. The CPU suite includes actual mount isolation, CRIU
capture/restore, corruption recovery, workload authorization and fingerprint checks.
The peer suite exercises NIXL over TCP, topology selection, namespace permissions,
audience checks, grant revocation and simultaneous transfers.

For standalone rootful Podman, with no Kubernetes runtime operations:

```sh
bash daemon/e2e/podman.sh
```

This builds the `podman` daemon and `podman-test-workload` UBI 10 targets, then checks
capture/restore, policy-derived identity, changed-input refusal and live grant
revocation. `SKIP_BUILD=1` reuses both images, and `IMAGE`/`WORKLOAD_IMAGE` select
them. The current Podman connection must be rootful and point to the daemon's Linux
host. See [standalone setup](../deploy/podman/README.md) for policy and Quadlets.

LWS gives different ordinals distinct hostnames and leader addresses. The disaggregated
suite verifies cold boots for those differing fingerprints, matching restores when an
ordinal is replaced, separate role/revision stores, and multi-pod-group refusal.

## GPU and RDMA

Build and publish the `e2e-peers` Docker target for the cluster's architecture, preferably
using a native builder. Pass the immutable image digest. The scripts require an explicit
context and a dedicated namespace labelled `app.kubernetes.io/part-of=snapshotd-e2e`.
They never update the existing production daemon. Time-slice tests use a separate opt-in
label, store and TLS listener. They allocate two GPUs on the named node, one in each of
two namespaces; each process holds and verifies 64 MiB. No model downloads are needed.

```sh
CONTEXT=coreweave-waldorf NODE=<gpu-node> \
NAMESPACE=<dedicated-test-namespace> IMAGE=<e2e-peers-image@sha256:digest> \
IMAGE_PULL_SECRET=<optional-pull-secret> OUT=/tmp/snapshotd-timeslice \
  bash daemon/e2e/timeslice.sh

CONTEXT=coreweave-waldorf NAMESPACE=<dedicated-test-namespace> \
SOURCE_NODE=<rdma-node-a> TARGET_NODE=<rdma-node-b> \
IMAGE=<e2e-peers-image@sha256:digest> IMAGE_PULL_SECRET=<optional-pull-secret> \
OUT=/tmp/snapshotd-rdma bash daemon/e2e/rdma.sh
```

Time-slice testing also requires grpcurl, OpenSSL and Python 3. It creates a second namespace
with the suffix `-other`; private-image pull credentials must exist in both namespaces.
The test checks TLS-only access, token audience, operation/job/namespace authorization,
status isolation, revocation and two real CUDA checkpoint/restore cycles. A same-named
job in the other namespace must keep progressing while the authorized job is saved.

RDMA testing requests one `rdma/ib` device on each node. `UCX_TLS=rc,self,cuda_copy`
disables TCP data transport while satisfying NIXL's CUDA capability check on GPU nodes.
Set `UCX_NET_DEVICES` to active InfiniBand ports if the host also exposes unusable RoCE
interfaces (for example, `ibp0:1` on Waldorf). It compares SHA-256 hashes after transferring 64 MiB, nested paths and small/empty files,
and requires RDMA lane evidence in the UCX logs. This tests host-file RDMA, not GPU-direct
buffers or a full vLLM/CRIU GPU migration.

`KEEP=1` retains remote test resources. Otherwise, scripts remove their pods/RBAC/configuration;
namespaces and externally provided pull secrets remain for the caller to remove. `OUT`
contains daemon/transport logs and verification results. ServiceAccount tokens and TLS
private keys are not saved there.
