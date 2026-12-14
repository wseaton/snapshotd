#!/bin/bash
# Run after run.sh against its disposable cluster and captured HTTP stand-in.
set -euo pipefail
cd "$(dirname "$0")/../.."
CLUSTER=${CLUSTER:-snapshotd-e2e}
k() { kubectl --context "kind-$CLUSTER" "$@"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
on_node() { k -n snapshotd exec ds/snapshotd -c snapshotd -- "$@"; }
source_pod=$(k get pods -l app=stand-in -o jsonpath='{.items[0].metadata.name}')
template=$(k get pod "$source_pod" -o json)
hash=$(jq -r '.metadata.labels["pod-template-hash"]' <<<"$template")
image="/store/default/stand-in/$hash/image"
original=$(on_node cat "$image/manifest.json")
jq -e '.attestation.fingerprint | .format == 1 and (.image | test("^sha256:[a-f0-9]{64}$")) and (.configuration | test("^sha256:[a-f0-9]{64}$")) and .model == "none"' <<<"$original" >/dev/null \
  || fail "the checkpoint lacks a valid immutable fingerprint"
# run.sh can recapture while an older donor still serves. Compare with the
# current checkpoint's donor, not whichever Deployment pod sorts first.
source_ip=$(jq -r '.address' <<<"$original")
source_info=$(on_node stand-in info --http "$source_ip:8000")
owner=$(jq '.attestation.owner | {apiVersion:.api_version,kind,name,uid,controller:true}' <<<"$original")
pods=(fingerprint-match fingerprint-config fingerprint-model fingerprint-image fingerprint-legacy)
restore_manifest() {
  k -n snapshotd exec -i ds/snapshotd -c snapshotd -- sh -c "cat > $image/manifest.json" <<<"$original"
}
cleanup() {
  restore_manifest || true
  k delete pod "${pods[@]}" --ignore-not-found --wait=false >/dev/null || true
}
trap cleanup EXIT
replica() {
  local name=$1 change=$2 expect=$3
  # Use the actual terminal controller identity and the existing revision. This
  # isolates fingerprint enforcement from the separate forged-owner tests.
  jq --arg name "$name" --arg change "$change" --argjson owner "$owner" '
    {apiVersion:"v1",kind:"Pod",
     metadata:{name:$name,labels:(.metadata.labels | .app=$name),annotations:.metadata.annotations,ownerReferences:[$owner]},spec:.spec}
    | if $change == "configuration" then .spec.containers[0].env = ((.spec.containers[0].env // []) + [{name:"FINGERPRINT_E2E",value:"changed"}])
      elif $change == "model" then .metadata.annotations["snapshot.llm-d.ai/model-digest"] = ("sha256:" + ("b" * 64))
      else . end' <<<"$template" | k apply -f - >/dev/null
  k wait "pod/$name" --for=condition=Ready --timeout=180s
  local address actual
  address=$(k get "pod/$name" -o jsonpath='{.status.podIP}')
  actual=$(on_node stand-in info --http "$address:8000")
  [[ $actual == *" Running" ]] || fail "$name is not running"
  if [ "$expect" = restore ]; then
    [ "$actual" = "$source_info" ] || fail "a matching fingerprint did not restore the captured process"
  else
    [ "$actual" != "$source_info" ] || fail "$name restored an incompatible checkpoint"
  fi
}
replica fingerprint-match unchanged restore
replica fingerprint-config configuration cold
replica fingerprint-model model cold
changed=$(jq '.attestation.fingerprint.image = ("sha256:" + ("c" * 64))' <<<"$original")
k -n snapshotd exec -i ds/snapshotd -c snapshotd -- sh -c "cat > $image/manifest.json" <<<"$changed"
replica fingerprint-image unchanged cold
[ "$(on_node cat "$image/manifest.json")" = "$changed" ] || fail "a fingerprint refusal replaced the checkpoint"
legacy=$(jq 'del(.attestation.fingerprint)' <<<"$original")
k -n snapshotd exec -i ds/snapshotd -c snapshotd -- sh -c "cat > $image/manifest.json" <<<"$legacy"
replica fingerprint-legacy unchanged cold
[ "$(on_node cat "$image/manifest.json")" = "$legacy" ] || fail "a legacy refusal replaced the checkpoint"
restore_manifest
k -n snapshotd logs ds/snapshotd -c snapshotd | grep 'immutable workload fingerprint differs or is missing' >/dev/null \
  || fail "fingerprint refusals were not reported"
echo "PASS: matching fingerprints restore; changed configuration, models, images and legacy fingerprints cold boot"
