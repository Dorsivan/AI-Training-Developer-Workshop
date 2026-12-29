"""Create a project-local TrainingRuntime from a real cluster template. Only prints JSON."""
import json
import os
import sys

API = "trainer.kubeflow.org/v1alpha1"
NAME = "l40s-router"
LABEL = {"demo": NAME}


def trainer(spec):
    jobs = spec["template"]["spec"]["replicatedJobs"]
    job = next(j for j in jobs if j["name"].lower() == "node")
    template = job["template"]["spec"]["template"]
    containers = template["spec"]["containers"]
    c = next(c for c in containers if c["name"] in ("node", "trainer"))
    return template, c


def runtime(source):
    spec = source["spec"]
    if source["apiVersion"] != API or "torch" not in spec["mlPolicy"]:
        raise ValueError("Expected a v1alpha1 torch-distributed runtime")
    template, c = trainer(spec)
    template.setdefault("metadata", {}).setdefault("labels", {}).update(LABEL)
    pod = template["spec"]
    pod.setdefault("nodeSelector", {})["nvidia.com/gpu.product"] = os.getenv("GPU_PRODUCT", "NVIDIA-L40S")
    terms = pod.setdefault("affinity", {}).setdefault("podAntiAffinity", {}).setdefault(
        "requiredDuringSchedulingIgnoredDuringExecution", [])
    terms.append({"labelSelector": {"matchLabels": LABEL}, "topologyKey": "kubernetes.io/hostname"})
    pod.setdefault("volumes", []).append({"name": "router-data", "persistentVolumeClaim": {"claimName": os.environ["PVC"]}})
    c.setdefault("volumeMounts", []).append({"name": "router-data", "mountPath": "/shared"})
    c.setdefault("env", []).append({"name": "WORKER_HOST", "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}})
    c["image"] = os.environ["IMAGE"]
    c["command"] = ["torchrun", "/opt/l40s/train.py"]
    c.pop("args", None)
    return {"apiVersion": API, "kind": "TrainingRuntime", "metadata": {"name": NAME}, "spec": spec}


def job(mode):
    workers = {"probe": 2, "single": 1, "dual": 2, "quad": 4}[mode]
    labels = {}
    if os.getenv("QUEUE"):
        labels["kueue.x-k8s.io/queue-name"] = os.environ["QUEUE"]
    resources = {"nvidia.com/gpu": "1", "memory": "16Gi", "cpu": "4"}
    return {"apiVersion": API, "kind": "TrainJob", "metadata": {"name": NAME+"-"+mode, "labels": labels},
            "spec": {"runtimeRef": {"name": NAME, "kind": "TrainingRuntime"},
                     "trainer": {"numNodes": workers, "command": ["torchrun", "/opt/l40s/train.py"],
                                 "resourcesPerNode": {"requests": resources, "limits": resources},
                                 "env": [{"name": "EXPECTED_WORKERS", "value": str(workers)},
                                         {"name": "RUN_MODE", "value": mode},
                                         {"name": "NCCL_DEBUG", "value": "INFO" if mode == "probe" else "WARN"}]}}}


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "base":
        print(trainer(json.load(sys.stdin)["spec"])[1]["image"])
    else:
        print(json.dumps(runtime(json.load(sys.stdin)) if mode == "runtime" else job(mode), indent=2))
