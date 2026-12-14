#!/bin/bash
# Standalone CPU capture/restore through rootful Podman's native API; no Kubernetes.
# Uses the current Podman connection (including a remote rootful Linux host).
# Build locally with Docker/buildx or set SKIP_BUILD=1 with an up-to-date e2e image.
set -euo pipefail
cd "$(dirname "$0")/../.."
PREFIX=${PREFIX:-snapshotd-podman-e2e}
IMAGE=${IMAGE:-localhost/snapshotd-podman:dev}
WORKLOAD_IMAGE=${WORKLOAD_IMAGE:-localhost/snapshotd-podman-workload:dev}
OUT=${OUT:-$(mktemp -d)}
METRICS_PORT=${METRICS_PORT:-19191}
[[ $PREFIX =~ ^[a-z0-9-]+$ ]] || { echo 'invalid test prefix' >&2; exit 1; }
mkdir -p "$OUT"
[ "$(podman info --format '{{.Host.Security.Rootless}}')" = false ] || { echo 'rootful Podman is required' >&2; exit 1; }
for name in "$PREFIX-agent" "$PREFIX-a" "$PREFIX-b" "$PREFIX-changed" "$PREFIX-denied"; do
  if podman container exists "$name"; then echo "test container already exists: $name" >&2; exit 1; fi
done
for volume in "$PREFIX-policy" "$PREFIX-store"; do
  if podman volume exists "$volume"; then echo "test volume already exists: $volume" >&2; exit 1; fi
done
cleanup() {
  podman logs "$PREFIX-agent" > "$OUT/daemon.log" 2>&1 || true
  if [ "${KEEP:-0}" != 1 ]; then
    podman rm -f "$PREFIX-agent" "$PREFIX-a" "$PREFIX-b" "$PREFIX-changed" "$PREFIX-denied" >/dev/null 2>&1 || true
    podman volume rm "$PREFIX-policy" "$PREFIX-store" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
if [ "${SKIP_BUILD:-0}" != 1 ]; then
  docker build --load --target podman -t "$IMAGE" -f images/snapshotd/Dockerfile .
  docker build --load --target podman-test-workload -t "$WORKLOAD_IMAGE" -f images/snapshotd/Dockerfile .
fi
image=$(podman image inspect "$WORKLOAD_IMAGE" --format '{{.Id}}')
image="sha256:${image#sha256:}"
podman volume create "$PREFIX-policy" >/dev/null
podman volume create "$PREFIX-store" >/dev/null
policy() {
  python3 - "$PREFIX" "$image" "$1" <<'PY'
import json,sys
prefix,image,allow=sys.argv[1:]
print(json.dumps({'version':1,'authority':prefix,'namespace':'podman-e2e','workloads':[
    {'name':'stand-in','revision':'v1','principal':'worker','containers':[prefix+s for s in ['-a','-b','-changed','-denied']],
     'image':image,'model_digest':'none','read_checkpoint':allow=='true'}]}))
PY
}
write_policy() {
  policy "$1" | podman run --rm -i --security-opt label=disable -v "$PREFIX-policy:/config" --entrypoint sh "$IMAGE" \
    -c 'umask 077; cat > /config/policy.next; mv /config/policy.next /config/policy.json'
}
write_policy true
podman run -d --name "$PREFIX-agent" --privileged --pid=host --network=host --security-opt label=disable \
  -v /run/podman/podman.sock:/run/podman/podman.sock:ro \
  -v "$PREFIX-policy:/etc/snapshotd:ro" -v "$PREFIX-store:/store" \
  --entrypoint snapshotd "$IMAGE" node --platform podman --podman-policy /etc/snapshotd/policy.json \
  --store-dir /store --tools-dir /opt/tools --min-free-gib 0 --poll-s 1 --retry-s 1 \
  --metrics-listen "127.0.0.1:$METRICS_PORT" > "$OUT/agent-id"
start() {
  local name=$1; shift
  podman run -d --name "$name" --hostname snapshotd-model --no-hosts --dns=none \
    --label snapshot.llm-d.ai/workload=forged-label "$@" \
    --entrypoint snapshotd-shim "$WORKLOAD_IMAGE" -- stand-in serve >/dev/null
}
info() {
  local ip
  ip=$(podman inspect "$1" --format '{{.NetworkSettings.IPAddress}}')
  podman exec "$PREFIX-agent" stand-in info "$ip:50051" 2>/dev/null
}
ready() {
  for _ in $(seq 120); do
    value=$(info "$1" || true)
    if [[ $value == *' Running' ]]; then echo "$value"; return; fi
    sleep 1
  done
  echo "container did not become ready: $1" >&2
  podman logs "$PREFIX-agent" >&2
  return 1
}
start "$PREFIX-a"
first=$(ready "$PREFIX-a")
# Serving follows successful publication; wait for the daemon log too.
for _ in $(seq 60); do
  log=$(podman logs "$PREFIX-agent" 2>&1)
  grep -q 'checkpoint published on this node' <<<"$log" && break
  sleep 1
done
log=$(podman logs "$PREFIX-agent" 2>&1)
grep -q 'checkpoint published on this node' <<<"$log"
start "$PREFIX-b"
second=$(ready "$PREFIX-b")
[ "$first" = "$second" ] || { echo "matching replacement did not restore: $first / $second" >&2; exit 1; }
expected_label=$(podman inspect "$PREFIX-b" --format '{{.ProcessLabel}}')
if [ -n "$expected_label" ]; then
  processes=$(podman top "$PREFIX-b" hpid args)
  server_pid=$(awk '$2 == "stand-in" && $3 == "serve" { print $1 }' <<<"$processes")
  [[ $server_pid =~ ^[0-9]+$ ]] || { echo 'restored server PID is ambiguous' >&2; exit 1; }
  actual_label=$(podman exec "$PREFIX-agent" cat "/proc/$server_pid/attr/current")
  [ "$actual_label" = "$expected_label" ] || { echo 'restored server has another container SELinux label' >&2; exit 1; }
  echo 'Restored server carries the target Podman SELinux label'
fi
start "$PREFIX-changed" -e SNAPSHOTD_E2E_CHANGED=1
changed=$(ready "$PREFIX-changed")
[ "$first" != "$changed" ] || { echo 'changed configuration reused checkpoint' >&2; exit 1; }
write_policy false
start "$PREFIX-denied"
denied=$(ready "$PREFIX-denied")
[ "$first" != "$denied" ] || { echo 'revoked workload reused checkpoint' >&2; exit 1; }
log=$(podman logs "$PREFIX-agent" 2>&1)
[ "$(grep -c 'checkpoint published on this node' <<<"$log")" = 1 ] || { echo 'refused workload changed the checkpoint store' >&2; exit 1; }
grep -q 'local policy does not grant checkpoint access' <<<"$log"
echo 'PASS: standalone Podman capture/restore, policy-derived identity, changed-input cold boot and live grant revocation'
