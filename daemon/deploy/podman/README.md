# Standalone Podman on RHEL 10

The Podman adapter uses the rootful native API on `/run/podman/podman.sock`, with no
Kubernetes API, CRI socket, kubelet, or Kubernetes credentials. The initial supported
shape is one container per workload instance, private PID/UTS namespaces, and one
bridge network. Rootless containers and Podman pods are refused for checkpointing.

RHEL 10 is the target host. The local E2E suite can also run against a rootful Podman
VM. A UBI 10 test workload verifies the RHEL 10 userspace boundary; this is not a
substitute for testing the actual RHEL kernel, SELinux policy, and GPU driver.

## Build and configure

On the target rootful Podman host, from the repository root:

```sh
sudo podman build --target podman -t localhost/snapshotd-podman:dev -f images/snapshotd/Dockerfile .
sudo podman build --target podman-test-workload -t localhost/snapshotd-podman-workload:dev -f images/snapshotd/Dockerfile .
sudo install -d -m 0755 /etc/snapshotd /var/lib/snapshotd
sudo install -m 0600 daemon/deploy/podman/policy.example.json /etc/snapshotd/policy.json
sudo sh -c 'umask 077; test -e /etc/snapshotd/store.key || openssl rand -hex 32 > /etc/snapshotd/store.key'
sudo podman image inspect localhost/snapshotd-podman-workload:dev --format '{{.Id}}'
```

Set the policy's `image` to `sha256:` followed by that image configuration ID (do
not duplicate the prefix if present). Choose a stable, unique `authority` and keep
it with the store. The policy example deliberately has an invalid image placeholder
until configured. Container **names** in `containers` are exact administrator-owned
registrations; no wildcard or runtime label grants access. The rootful Podman socket
is an administrative trust boundary and must not be exposed to workloads.

The daemon image bundles CRIU's non-glibc libraries and checks their required glibc
symbols against 2.39. The example workload uses UBI 10. Both are CPU demonstration
images; a production CUDA workload needs the CUDA/cuInterpose tool bundle and driver
integration already required by snapshotd, followed by GPU validation on that host.

Install the Quadlets after configuring the policy:

```sh
sudo install -m 0644 daemon/deploy/podman/snapshotd.container daemon/deploy/podman/stand-in.container /etc/containers/systemd/
sudo systemctl enable --now podman.socket
sudo systemctl daemon-reload
sudo systemctl start snapshotd.service stand-in.service
sudo journalctl -u snapshotd.service -f
```

Quadlet generates services from `/etc/containers/systemd`; its `[Install]` section
controls boot activation. See the [Podman Quadlet documentation](https://docs.podman.io/en/latest/markdown/podman-systemd.unit.5.html)
and [RHEL 10 container documentation](https://docs.redhat.com/en/documentation/red_hat_enterprise_linux/10/html/building_running_and_managing_containers/introduction-to-containers).
The privileged daemon needs host PID and network access for namespace operations.
Only its container has SELinux labeling disabled; workload labeling remains enabled.
The Podman service socket remains local, as described in the [service documentation](https://docs.podman.io/en/latest/markdown/podman-system-service.1.html).

## Identity, compatibility, and policy changes

`authority`, `namespace`, `principal`, workload name, and revision come from the
root-owned policy, not labels. Podman scopes must start with `podman-`; persisted
owner identities also carry a Podman-specific API group. Only a running, registered
container with the pinned image configuration ID can contribute or reuse a checkpoint.

The fingerprint includes process environment/arguments, hostname, security and
resource configuration, mounts, network membership, generated hosts/resolver file
contents, allocated GPU UUIDs, and the declared model digest. Environment ordering
and the CLI command used to create an instance do not affect compatibility.
Generated hostnames or hosts-file IPs normally differ across replicas and therefore
cold boot. The CPU example fixes the hostname and uses image-provided hosts/resolver
files (`--no-hosts --dns=none`); production images must supply suitable static files
or accept cold boots for differing inputs. Do not remove application-relevant inputs
from fingerprinting simply to increase reuse.

External mounts must be read-only and backed by an operator-enforced immutable
artifact, with `model_digest: "sha256:<content digest>"`; the daemon does not rehash
large model files. Writable external mounts, Podman secrets, shared PID/UTS/network
namespaces, and user-namespace remapping are refused. GPU UUIDs in `gpus` must match
exactly the numbered NVIDIA devices visible in the container. GPU behavior on
standalone Podman is not yet hardware-validated.

The policy and every parent directory must be root-owned and not group/world
writable; symlinks are refused. Mount the **directory**, not just the policy file,
so atomic replacement is visible inside the service. Set `read_checkpoint: false`
to deny new checkpoint operations immediately. Existing serving processes continue.
Changing workload identity, revision, image, model, GPU allocation, or job assignment
requires a daemon restart; the adapter detects and refuses stale registrations.
The checkpoint store persists across restarts and must have exactly one daemon writer.
The Quadlet uses `/etc/snapshotd/store.key` for encryption at rest; preserve this key
with the store. Without a configured key file, the daemon uses an ephemeral key and
previous checkpoints cannot be reused after a restart.

## Optional remote API authorization

With a NIXL-enabled daemon image, peer transfer can use local policy as well. The CPU
`podman` image does not include NIXL. Time-slice listeners still require TLS. There
are no remote grants by default. A `clients` entry has this shape:

```json
{
  "name": "orchestrator",
  "token_sha256": "sha256:<SHA-256 of a random bearer token>",
  "audience": "snapshotd-timeslice",
  "expires_unix": 0,
  "permissions": [
    {"namespace": "podman-serving", "resource": "timeslicejobs", "subresource": "snapshot", "name": "training", "verb": "update"}
  ]
}
```

Generate at least 32 random bytes for each token, distribute the token securely to
its client, and store only its SHA-256 digest in policy. Set an explicit future Unix
expiry; zero expires immediately. Use separate tokens for `snapshotd-peers` and
`snapshotd-timeslice`. `job` on a workload registers its time-slice job label. Set `checkpoint: false`
for time-slice-only processes that do not run the checkpoint shim.
Permissions use the same resources/actions as the Kubernetes adapter; omitted/null
`name` grants all names of that resource in the specified scope. Polling, restore,
status, and node inventory need their own grants. Every authorization reloads policy
and checks expiry, so removing a client or rotating its token revokes it without a
restart. Local client credentials and workload principals are separate identities.

## E2E

```sh
bash daemon/e2e/podman.sh
```

The test uses only Podman for runtime operations. Its default build uses Docker/
buildx; `SKIP_BUILD=1` uses already-built images. It verifies capture/restore between
registered containers, restoration of the target container's SELinux label, label
spoof resistance, differing-input cold boots, live checkpoint-grant revocation,
and preservation of the original store. `KEEP=1`
retains the named test containers/volumes; otherwise only those test resources are
removed. `OUT` receives diagnostics. Use a fresh `PREFIX` for independent runs.
