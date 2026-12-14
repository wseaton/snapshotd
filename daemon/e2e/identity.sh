#!/bin/bash
# Run after run.sh's capture/restore checks, against the same disposable cluster.
set -euo pipefail
cd "$(dirname "$0")/../.."
CLUSTER=${CLUSTER:-snapshotd-e2e}
k() { kubectl --context "kind-$CLUSTER" "$@"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
on_node() { k -n snapshotd exec ds/snapshotd -c snapshotd -- "$@"; }
info() { on_node stand-in info --http "$1:8000"; }
source_pod=$(k get pods -l app=stand-in -o jsonpath='{.items[0].metadata.name}')
template=$(k get pod "$source_pod" -o json)
hash=$(jq -r '.metadata.labels["pod-template-hash"]' <<<"$template")
image="/store/default/stand-in/$hash/image"
original=$(on_node cat "$image/manifest.json")
# run.sh can recapture while an older donor still serves. Compare with the
# current checkpoint's donor, not whichever Deployment pod sorts first.
source_ip=$(jq -r '.address' <<<"$original")
source_info=$(info "$source_ip")
cleanup() {
  k -n snapshotd exec -i ds/snapshotd -c snapshotd -- sh -c "cat > $image/manifest.json" <<<"$original" || true
  k apply -k daemon/e2e/access >/dev/null || true
  k delete pod identity-spoof identity-legacy identity-denied --ignore-not-found --wait=false >/dev/null || true
}
trap cleanup EXIT
standalone() {
  local name=$1
  # Copy the same labels (including workload and revision) but no ownerReferences.
  jq --arg name "$name" '{apiVersion:"v1",kind:"Pod",
    metadata:{name:$name,labels:(.metadata.labels | .app=$name),annotations:.metadata.annotations},spec:.spec}' <<<"$template" | k apply -f -
  k wait "pod/$name" --for=condition=Ready --timeout=180s
  local address
  address=$(k get "pod/$name" -o jsonpath='{.status.podIP}')
  [ "$(info "$address")" != "$source_info" ] || fail "$name restored another controller's process"
}
standalone identity-spoof
on_node cat "$image/manifest.json" | jq -e '.attestation.owner.kind == "Deployment" and .attestation.owner.name == "stand-in"' >/dev/null
# Legacy images must not bypass the same ownership check.
legacy=$(jq 'del(.attestation)' <<<"$original")
k -n snapshotd exec -i ds/snapshotd -c snapshotd -- sh -c "cat > $image/manifest.json" <<<"$legacy"
standalone identity-legacy
k -n snapshotd exec -i ds/snapshotd -c snapshotd -- sh -c "cat > $image/manifest.json" <<<"$original"
# An explicit opt-in and matching labels cannot replace authorization.
k delete rolebinding snapshotd-checkpoint-reader
standalone identity-denied
k -n snapshotd logs ds/snapshotd -c snapshotd | grep 'checkpoint-access-denied' >/dev/null \
  || fail "authorization denial was not reported"
test "$(on_node cat "$image/manifest.json")" = "$original" \
  || fail "a refused workload changed the stored checkpoint"
echo "PASS: forged labels, legacy images and denied authorization cold boot"
