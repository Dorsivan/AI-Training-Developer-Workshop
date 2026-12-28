"""Fictional routing policy. Each case has three training and two held-out descriptions."""
import random

CASES = {
    "CEDAR": [
        "Pod is Pending. FailedScheduling reports Insufficient nvidia.com/gpu.",
        "No worker has enough free nvidia.com/gpu for this inference pod.",
        "GPU request cannot be met on any eligible worker, pod unscheduled.",
        "All accelerators are allocated. Scheduler cannot place this model.",
        "Inference pod needs two GPUs and each eligible machine only has one free.",
    ],
    "MICA": [
        "ImagePullBackOff. Registry authentication required when pulling the image.",
        "ErrImagePull. Container registry rejected the supplied credentials.",
        "Kubelet failed to pull the container image, unauthorized.",
        "Private registry returned 401 while fetching a container manifest.",
        "Image download denied because the pull secret expired.",
    ],
    "ORBIT": [
        "PersistentVolumeClaim remains Pending because no matching volume is available.",
        "FailedBinding. No persistent volumes available for this claim.",
        "Pod has unbound immediate PersistentVolumeClaims.",
        "Storage request cannot bind to any PV matching the requested access mode.",
        "PVC has waited 20 minutes for a compatible disk to be provisioned.",
    ],
    "DELTA": [
        "Last State Terminated. Reason OOMKilled. Container exceeded its memory limit.",
        "Container was killed by cgroup after exceeding the RAM limit.",
        "Pod restarts with OOMKilled while loading model into host memory.",
        "Linux OOM killer stopped the process at the container RAM ceiling.",
        "Memory cgroup out of memory. Server killed with exit code 137.",
    ],
    "EMBER": [
        "Route TLS certificate has expired.",
        "HTTPS request rejected. x509 certificate is past its expiry date.",
        "Ingress endpoint serves an expired server certificate.",
        "Browser warns that the certificate on the public route expired yesterday.",
        "TLS handshake fails because the server certificate passed its notAfter date.",
    ],
    "FROST": [
        "Service name cannot be resolved. DNS lookup returns NXDOMAIN.",
        "CoreDNS reports SERVFAIL for service lookup.",
        "Application unable to resolve internal hostname via cluster DNS.",
        "nslookup of the service address fails, but connecting by IP works.",
        "Pods cannot resolve any svc.cluster.local names.",
    ],
}
SYSTEM = ("Route this OpenShift incident. Respond with just one internal queue code. "
          "Allowed codes are " + ", ".join(CASES) + ".")


def dataset(steps=80, batch=32):
    rng = random.Random(42)
    train = []
    for i in range(steps * batch):
        code = list(CASES)[i % len(CASES)]
        problem = rng.choice(CASES[code][:3])
        text = f"Incident {i+1} | namespace {rng.choice(['inference','store','api','apps'])}-{rng.randrange(100)} | {problem}"
        train.append((text, code))
    rng.shuffle(train)
    test = [(f"Project payments | {s}", code) for code, cases in CASES.items() for s in cases[3:]]
    return train, test


def shard(step, micro, rank, world, size=8, batch=32):
    start = step * batch + (micro * world + rank) * size
    return slice(start, start + size)
