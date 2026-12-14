"""Render isolated GPU E2E resources; all identities are specific to this run."""
import json
import os
import pathlib
import sys

namespace, node, image = sys.argv[1:]
other = namespace + "-other"
items = []

def add(kind, name, namespace=None, **fields):
    version = "rbac.authorization.k8s.io/v1" if kind in ("Role", "RoleBinding", "ClusterRole", "ClusterRoleBinding") else "v1"
    metadata = {"name": name}
    if namespace:
        metadata["namespace"] = namespace
    items.append({"apiVersion": version, "kind": kind, "metadata": metadata, **fields})

def binding(kind, name, role, account, ns=None):
    add(kind, name, ns, roleRef={"apiGroup": "rbac.authorization.k8s.io", "kind": "Role" if kind == "RoleBinding" else "ClusterRole", "name": role},
        subjects=[{"kind": "ServiceAccount", "name": account, "namespace": namespace}])

for account in ("node-agent", "operator", "denied"):
    add("ServiceAccount", account, namespace)
role = namespace + "-node"
add("ClusterRole", role, rules=[
    {"apiGroups": ["authentication.k8s.io"], "resources": ["tokenreviews"], "verbs": ["create"]},
    {"apiGroups": ["authorization.k8s.io"], "resources": ["subjectaccessreviews"], "verbs": ["create"]},
    {"apiGroups": [""], "resources": ["pods"], "verbs": ["get"]},
])
binding("ClusterRoleBinding", role, role, "node-agent")
add("Role", "operator", namespace, rules=[
    {"apiGroups": ["snapshot.llm-d.ai"], "resources": ["timeslicejobs/snapshot", "timeslicejobs/restore"], "resourceNames": ["shared"], "verbs": ["update"]},
    {"apiGroups": ["snapshot.llm-d.ai"], "resources": ["timeslicejobs/operations"], "resourceNames": ["shared"], "verbs": ["get"]},
    {"apiGroups": ["snapshot.llm-d.ai"], "resources": ["timeslicejobs"], "verbs": ["list"]},
])
binding("RoleBinding", "operator", "operator", "operator", namespace)
add("Pod", "node-agent", namespace, spec={
    "serviceAccountName": "node-agent", "hostPID": True, "nodeSelector": {"kubernetes.io/hostname": node}, "restartPolicy": "Never", "terminationGracePeriodSeconds": 2,
    "containers": [{"name": "agent", "image": image, "command": ["snapshotd", "node"],
        "args": ["--store-dir=/store", "--tools-dir=/opt/tools", "--label=e2e.snapshotd.io/workload",
                 "--timeslice-listen=0.0.0.0:9001", "--timeslice-job-label=e2e.snapshotd.io/job",
                 "--timeslice-tls-cert=/tls/tls.crt", "--timeslice-tls-key=/tls/tls.key"],
        "env": [{"name": "NVIDIA_VISIBLE_DEVICES", "value": "all"}, {"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility"}],
        "securityContext": {"privileged": True}, "resources": {"requests": {"cpu": "1", "memory": "1Gi"}},
        "readinessProbe": {"httpGet": {"path": "/readyz", "port": 9090}, "periodSeconds": 2},
        "volumeMounts": [{"name": name, "mountPath": mount, "readOnly": name != "store"} for name, mount in
                         [("tls", "/tls"), ("store", "/store"), ("runtime", "/run/containerd"), ("pod-resources", "/var/lib/kubelet/pod-resources")]]}],
    "volumes": [{"name": "tls", "secret": {"secretName": "timeslice-tls"}}, {"name": "store", "emptyDir": {}},
                {"name": "runtime", "hostPath": {"path": "/run/containerd"}}, {"name": "pod-resources", "hostPath": {"path": "/var/lib/kubelet/pod-resources"}}],
})
program = pathlib.Path(__file__).with_name("cuda_memory.py").read_text()
for ns, name in [(namespace, "cuda-a"), (other, "cuda-b")]:
    add("ConfigMap", "cuda-memory", ns, data={"cuda_memory.py": program})
    add("Pod", name, ns, spec={
        "automountServiceAccountToken": False, "restartPolicy": "Never", "terminationGracePeriodSeconds": 2, "nodeSelector": {"kubernetes.io/hostname": node},
        "containers": [{"name": "main", "image": image, "command": ["python3", "/test/cuda_memory.py"],
            "env": [{"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility"}],
            "resources": {"requests": {"cpu": "1", "memory": "1Gi", "nvidia.com/gpu": "1"}, "limits": {"memory": "2Gi", "nvidia.com/gpu": "1"}},
            "readinessProbe": {"exec": {"command": ["test", "-f", "/tmp/progress.json"]}, "periodSeconds": 2},
            "volumeMounts": [{"name": "test", "mountPath": "/test", "readOnly": True}]}],
        "volumes": [{"name": "test", "configMap": {"name": "cuda-memory"}}],
    })
    items[-1]["metadata"]["labels"] = {"e2e.snapshotd.io/job": "shared"}
if os.environ.get("IMAGE_PULL_SECRET"):
    for item in items:
        if item["kind"] == "Pod":
            item["spec"]["imagePullSecrets"] = [{"name": os.environ["IMAGE_PULL_SECRET"]}]
print(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}))
