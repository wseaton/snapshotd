#!/bin/bash
# Real GPU checkpoint/restore through TLS and Kubernetes authorization.
# Requires CONTEXT, NODE, IMAGE (the e2e-peers target), and a dedicated NAMESPACE.
# Requires kubectl, grpcurl, openssl, jq, Python 3. KEEP=1 preserves test resources.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${CONTEXT:?}" "${NODE:?}" "${IMAGE:?}" "${NAMESPACE:?}"
OTHER="$NAMESPACE-other"
PORT=${PORT:-19346}
OUT=${OUT:-$(mktemp -d)}
mkdir -p "$OUT"
certs=$(mktemp -d)
forward=
k() { kubectl --context "$CONTEXT" "$@"; }
fail() { echo "FAIL: $*" >&2; k -n "$NAMESPACE" logs node-agent -c agent --tail=40 >&2 || true; exit 1; }
cleanup() {
  [ -z "$forward" ] || kill "$forward" 2>/dev/null || true
  k -n "$NAMESPACE" logs node-agent -c agent > "$OUT/daemon.log" 2>&1 || true
  rm "$certs/tls.crt" "$certs/tls.key"
  rmdir "$certs"
  if [ "${KEEP:-0}" != 1 ]; then
    k delete -f "$OUT/resources.json" --ignore-not-found --wait=false >/dev/null || true
    k -n "$NAMESPACE" delete secret timeslice-tls --ignore-not-found >/dev/null || true
  fi
}
# Refuse existing namespaces not explicitly owned by these disposable tests.
for ns in "$NAMESPACE" "$OTHER"; do
  if [ -n "$(k get ns "$ns" --ignore-not-found -o name)" ]; then
    [ "$(k get ns "$ns" -o jsonpath='{.metadata.labels.app\.kubernetes\.io/part-of}')" = snapshotd-e2e ] \
      || fail "$ns is not a disposable snapshotd E2E namespace"
  else
    k create namespace "$ns"
    k label namespace "$ns" app.kubernetes.io/part-of=snapshotd-e2e
  fi
done
trap cleanup EXIT
k -n "$NAMESPACE" delete pod node-agent cuda-a --ignore-not-found --wait=true
k -n "$OTHER" delete pod cuda-b --ignore-not-found --wait=true
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 1 \
  -subj /CN=snapshotd-timeslice -addext subjectAltName=DNS:snapshotd-timeslice \
  -keyout "$certs/tls.key" -out "$certs/tls.crt" >/dev/null 2>&1
k -n "$NAMESPACE" create secret tls timeslice-tls --cert="$certs/tls.crt" --key="$certs/tls.key" \
  --dry-run=client -o yaml | k apply -f - >/dev/null
python3 daemon/e2e/timeslice-resources.py "$NAMESPACE" "$NODE" "$IMAGE" > "$OUT/resources.json"
k apply -f "$OUT/resources.json"
k -n "$NAMESPACE" wait pod/node-agent pod/cuda-a --for=condition=Ready --timeout=300s
k -n "$OTHER" wait pod/cuda-b --for=condition=Ready --timeout=300s
kubectl --context "$CONTEXT" -n "$NAMESPACE" port-forward --address 127.0.0.1 pod/node-agent "$PORT:9001" > "$OUT/forward.log" 2>&1 &
forward=$!
for _ in $(seq 50); do
  grep -q 'Forwarding from' "$OUT/forward.log" && break
  kill -0 "$forward" 2>/dev/null || fail "port-forward exited"
  sleep 0.2
done
operator=$(k -n "$NAMESPACE" create token operator --audience snapshotd-timeslice --duration 1h)
denied=$(k -n "$NAMESPACE" create token denied --audience snapshotd-timeslice --duration 1h)
wrong=$(k -n "$NAMESPACE" create token operator --audience snapshotd-peers --duration 1h)
method=snapshot_agent.v1alpha1.SnapshotAgentService
rpc() {
  local token=$1 action=$2 body=$3; shift 3
  local headers=(-H "x-snapshotd-e2e: true")
  [ -z "$token" ] || headers=(-H "authorization: Bearer $token")
  grpcurl -max-time 30 -cacert "$certs/tls.crt" -authority snapshotd-timeslice \
    -import-path daemon/proto/timeslice -proto snapshot_agent.proto \
    "${headers[@]}" "$@" -d "$body" "127.0.0.1:$PORT" "$method/$action"
}
refuse() {
  local expected=$1; shift
  if rpc "$@" > "$OUT/refusal.txt" 2>&1; then fail "request unexpectedly succeeded"; fi
  grep -q "Code: $expected" "$OUT/refusal.txt" || fail "expected $expected: $(cat "$OUT/refusal.txt")"
}
job=$(jq -nc --arg id "$NAMESPACE/shared" '{job_id:$id}')
other_job=$(jq -nc --arg id "$OTHER/shared" '{job_id:$id}')
refuse Unauthenticated '' Snapshot "$job"
refuse Unauthenticated "$wrong" Snapshot "$job"
refuse PermissionDenied "$denied" Snapshot "$job"
refuse PermissionDenied "$operator" Snapshot "$other_job"
refuse PermissionDenied "$operator" Restore "$other_job"
refuse InvalidArgument "$operator" Snapshot '{"job_id":"shared"}'
refuse PermissionDenied "$operator" Status '{}' -H "x-snapshotd-namespace: $OTHER"
refuse PermissionDenied "$operator" Status '{}' -H "x-snapshotd-namespace: $NAMESPACE" -H 'x-snapshotd-node-metrics: true'
if grpcurl -plaintext -max-time 3 -import-path daemon/proto/timeslice -proto snapshot_agent.proto \
  -d '{}' "127.0.0.1:$PORT" "$method/Status" > "$OUT/plaintext.txt" 2>&1; then fail "plaintext was accepted"; fi
status() { rpc "$operator" Status '{}' -H "x-snapshotd-namespace: $NAMESPACE"; }
assert_state() {
  status > "$OUT/status.json"
  jq -e --arg id "$NAMESPACE/shared" --arg state "$1" \
    '(.jobStatuses | length) == 1 and .jobStatuses[0].jobId == $id and .jobStatuses[0].state == $state and ((.acceleratorStatuses // []) | length) == 0' \
    "$OUT/status.json" >/dev/null || fail "unexpected namespaced job state: $(cat "$OUT/status.json")"
}
assert_state JOB_STATE_RUNNING
operation() {
  local action=$1 id result state
  id=$(rpc "$operator" "$action" "$job" | jq -er .operationId)
  request=$(jq -nc --arg id "$id" '{operation_id:$id}')
  refuse PermissionDenied "$denied" GetOperation "$request"
  for _ in $(seq 60); do
    result=$(rpc "$operator" GetOperation "$request")
    state=$(jq -r .status <<<"$result")
    case "$state" in
      OPERATION_STATUS_COMPLETE) echo "$action complete: $id"; return ;;
      OPERATION_STATUS_FAILED) fail "$action failed: $result" ;;
    esac
    sleep 1
  done
  fail "$action timed out"
}
progress() { k -n "$1" exec "$2" -- cat /tmp/progress.json; }
for cycle in 1 2; do
  before=$(progress "$NAMESPACE" cuda-a | jq -r .iteration)
  other_before=$(progress "$OTHER" cuda-b | jq -r .iteration)
  operation Snapshot
  assert_state JOB_STATE_SAVED
  sleep 2
  [ "$(progress "$OTHER" cuda-b | jq -r .iteration)" -gt "$other_before" ] || fail "the other namespace's same-name job stopped"
  operation Restore
  assert_state JOB_STATE_RUNNING
  for _ in $(seq 20); do
    progress "$NAMESPACE" cuda-a > "$OUT/memory-$cycle.json"
    jq -e --argjson before "$before" '.intact and .iteration > $before' "$OUT/memory-$cycle.json" >/dev/null && break
    sleep 1
  done
  jq -e --argjson before "$before" '.intact and .iteration > $before' "$OUT/memory-$cycle.json" >/dev/null || fail "CUDA memory did not survive cycle $cycle"
done
k -n "$NAMESPACE" delete rolebinding operator >/dev/null
refuse PermissionDenied "$operator" Snapshot "$job"
echo 'PASS: TLS, audience, namespace/job authorization, operation polling, grant revocation and two real CUDA checkpoint/restore cycles'
