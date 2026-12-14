#!/bin/bash
# Transfer real files between two RDMA nodes with TCP data transport disabled.
# Requires CONTEXT, NAMESPACE (disposable), SOURCE_NODE, TARGET_NODE, IMAGE.
# IMAGE is the e2e-peers target; IMAGE_PULL_SECRET is optional. KEEP=1 preserves pods.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${CONTEXT:?}" "${NAMESPACE:?}" "${SOURCE_NODE:?}" "${TARGET_NODE:?}" "${IMAGE:?}"
[ "$SOURCE_NODE" != "$TARGET_NODE" ] || { echo 'two distinct nodes are required' >&2; exit 1; }
OUT=${OUT:-$(mktemp -d)}
mkdir -p "$OUT"
k() { kubectl --context "$CONTEXT" -n "$NAMESPACE" "$@"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
[ "$(k get ns "$NAMESPACE" -o jsonpath='{.metadata.labels.app\.kubernetes\.io/part-of}')" = snapshotd-e2e ] \
  || fail 'a disposable snapshotd E2E namespace is required'
cleanup() {
  for pod in rdma-send rdma-receive; do
    k exec "$pod" -- cat /tmp/transfer.log > "$OUT/$pod.log" 2>&1 || true
  done
  if [ "${KEEP:-0}" != 1 ]; then k delete pod rdma-send rdma-receive --ignore-not-found --wait=false >/dev/null || true; k delete networkpolicy rdma-e2e --ignore-not-found >/dev/null || true; fi
}
trap cleanup EXIT
k delete pod rdma-send rdma-receive --ignore-not-found --wait=true
python3 - "$NAMESPACE" "$SOURCE_NODE" "$TARGET_NODE" "$IMAGE" "${IMAGE_PULL_SECRET:-}" > "$OUT/resources.json" <<'PY'
import json, os, sys
ns, source, target, image, secret = sys.argv[1:]
items=[]
for name,node in [('rdma-send',source),('rdma-receive',target)]:
    command='sleep infinity'
    if name=='rdma-receive':
        command='mkdir -p /data/received; timeout 180 snapshotd transfer receive --dir /data/received --listen 0.0.0.0:7700 > /tmp/transfer.log 2>&1; echo $? > /tmp/transfer.exit; exec sleep infinity'
    spec={'automountServiceAccountToken':False,'restartPolicy':'Never','terminationGracePeriodSeconds':2,'nodeSelector':{'kubernetes.io/hostname':node},
          'containers':[{'name':'transfer','image':image,'command':['sh','-c',command],
            'env':[{'name':'UCX_TLS','value':'rc,self,cuda_copy'},{'name':'UCX_LOG_LEVEL','value':'info'}],
            'securityContext':{'privileged':True},
            'resources':{'requests':{'cpu':'1','memory':'256Mi','rdma/ib':'1'},'limits':{'memory':'2Gi','rdma/ib':'1'}},
            'volumeMounts':[{'name':'data','mountPath':'/data'}]}],
          'volumes':[{'name':'data','emptyDir':{}}]}
    if os.environ.get('UCX_NET_DEVICES'): spec['containers'][0]['env'].append({'name':'UCX_NET_DEVICES','value':os.environ['UCX_NET_DEVICES']})
    if secret: spec['imagePullSecrets']=[{'name':secret}]
    items.append({'apiVersion':'v1','kind':'Pod','metadata':{'name':name,'namespace':ns,'labels':{'e2e.snapshotd.io/transfer':'rdma'}},'spec':spec})
# Restrict the test receiver's control port to these two pods.
items.append({'apiVersion':'networking.k8s.io/v1','kind':'NetworkPolicy','metadata':{'name':'rdma-e2e','namespace':ns},'spec':{
    'podSelector':{'matchLabels':{'e2e.snapshotd.io/transfer':'rdma'}},'policyTypes':['Ingress'],
    'ingress':[{'from':[{'podSelector':{'matchLabels':{'e2e.snapshotd.io/transfer':'rdma'}}}]}]}})
print(json.dumps({'apiVersion':'v1','kind':'List','items':items}))
PY
k apply -f "$OUT/resources.json"
k wait pod/rdma-send pod/rdma-receive --for=condition=Ready --timeout=300s
for _ in $(seq 60); do
  k exec rdma-receive -- sh -c 'grep -q listening /tmp/transfer.log' 2>/dev/null && break
  sleep 1
done
k exec rdma-receive -- sh -c 'grep -q listening /tmp/transfer.log' || fail 'receiver did not listen'
ip=$(k get pod rdma-receive -o jsonpath='{.status.podIP}')
k exec rdma-send -- sh -c 'mkdir -p /data/source/nested; dd if=/dev/urandom of=/data/source/nested/data.bin bs=1048576 count=64 status=none; printf "snapshotd-rdma-e2e\n" > /data/source/small; touch /data/source/empty'
# The remote shell receives the receiver IP as its first positional argument.
# shellcheck disable=SC2016
k exec rdma-send -- sh -c 'timeout 120 snapshotd transfer send --dir /data/source --to "$1:7700" --slots 4 --slot-mib 4 > /tmp/transfer.log 2>&1' sh "$ip" \
  || fail 'RDMA send failed'
for _ in $(seq 30); do
  k exec rdma-receive -- test -f /tmp/transfer.exit 2>/dev/null && break
  sleep 1
done
[ "$(k exec rdma-receive -- cat /tmp/transfer.exit)" = 0 ] || fail 'receiver failed'
k exec rdma-send -- sh -c 'cd /data/source; sha256sum empty nested/data.bin small' > "$OUT/source.sha256"
k exec rdma-receive -- sh -c 'cd /data/received; sha256sum empty nested/data.bin small' > "$OUT/received.sha256"
cmp "$OUT/source.sha256" "$OUT/received.sha256" || fail 'received contents differ'
k exec rdma-send -- cat /tmp/transfer.log > "$OUT/rdma-send.log"
k exec rdma-receive -- cat /tmp/transfer.log > "$OUT/rdma-receive.log"
grep -Eq 'inter-node.*rma\(rc_(mlx5|verbs)/' "$OUT/rdma-send.log" "$OUT/rdma-receive.log" || fail 'no RDMA transport evidence in UCX logs'
echo "PASS: 64 MiB plus nested, small and empty files matched SHA-256 across $SOURCE_NODE and $TARGET_NODE with UCX_TLS=rc,self,cuda_copy"
