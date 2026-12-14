+++
title = "Time-slicing"
weight = 20

[extra]
mermaid = true
+++

With `SNAPSHOTD_TIMESLICE_LISTEN` set
([`components/timeslice`](https://github.com/wseaton/snapshotd/tree/main/daemon/deploy/components/timeslice)),
the daemon serves the `SnapshotAgentService` of
[llm-d-rl-time-slicing](https://github.com/llm-d-incubation/llm-d-rl-time-slicing), whose
orchestrator lets jobs take turns on a GPU. Clients must use the authenticated transport and
namespace-qualified IDs described below. A snapshot here pauses a job in place: processes stay alive, device memory goes to host
memory, nothing goes to the store.

{% mermaid() %}
sequenceDiagram
  participant J as job B (timeslice client)
  participant O as TimeSlice Orchestrator
  participant D as snapshotd, on the jobs' node
  J->>O: Acquire(job B, group)
  O->>D: Status
  D-->>O: job A running, job B saved
  O->>D: Snapshot(job A)
  D->>D: CUDA lock and checkpoint, every process of A's pods at once
  O->>D: GetOperation, until complete
  O->>D: Restore(job B)
  D->>D: CUDA restore and unlock
  O-->>J: granted
{% end %}

- `Status`: jobs in the requested namespace with a pod on the node (label
  `timeslice.io/job-id`) and their state. Node GPU memory is opt-in and separately authorized.
  Stateless; asks the driver and NVML each time.
- `Snapshot`, `Restore`: start an operation on the job's CUDA processes (`cuda` backend only).
- `GetOperation`: pending, complete or failed, and duration.
- `grpc.health.v1.Health`: serving.

The listener requires TLS. Provision `snapshotd-timeslice-tls` in the daemon namespace with
`tls.crt` and `tls.key`, and configure clients to verify the certificate and server name.
Standalone deployments set `SNAPSHOTD_TIMESLICE_TLS_CERT` and `SNAPSHOTD_TIMESLICE_TLS_KEY`.
The daemon refuses to start the API without them. Restart daemon pods after certificate renewal.

Every data or mutation RPC requires `authorization: Bearer <token>` metadata. Use a projected
ServiceAccount token with audience `snapshotd-timeslice`, and reload it as it rotates. TokenReview
and SubjectAccessReview failures deny the request; proxy identity headers are never trusted.
The health service remains available over TLS without a token.

`job_id` is `<namespace>/<label-value>` (for example, `training/job-a`), including in `Status`
responses. Equal label values in different namespaces are separate jobs. Bind the shipped,
unbound `snapshotd-timeslice-operator` ClusterRole with a RoleBinding in each job namespace to
the orchestrator ServiceAccount, or use narrower Roles under API group `snapshot.llm-d.ai`:

| RPC | Resource | Verb | Scope |
| --- | --- | --- | --- |
| Snapshot | `timeslicejobs/snapshot` | `update` | namespace, job name |
| Restore | `timeslicejobs/restore` | `update` | namespace, job name |
| GetOperation | `timeslicejobs/operations` | `get` | the operation's namespace and job |
| Status | `timeslicejobs` | `list` | namespace |

For `Status`, supply `x-snapshotd-namespace` metadata. It returns only that namespace's jobs.
To also receive node-wide accelerator inventory, set `x-snapshotd-node-metrics: true` and grant
cluster-scoped `get` on `timeslicenodes` (the optional `snapshotd-timeslice-node-reader` role).
Knowing an operation UUID does not grant permission to poll it.

The orchestrator dials `<node name>:9001` using TLS. Where node names do not resolve,
[`experiments/timeslice/run.sh`](https://github.com/wseaton/snapshotd/blob/main/experiments/timeslice/run.sh)
creates a headless Service per node. Those experimental clients need the TLS, token, namespace
metadata and qualified job-ID changes above before they can use the hardened API.

Without a DRA driver, `run.sh verl` has the two trainer pods open the GPU through the runtime's
device mount instead of a shared `ResourceClaim`. That is its only change to the project's
example. Results: [benchmarks](@/benchmarks.md#time-slicing).
