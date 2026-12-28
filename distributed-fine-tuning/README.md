# One adapter, two OpenShift workers

Show a small model learning fictional support queue codes while two NVIDIA L40S workers share a fixed amount of training. This example targets OpenShift AI 3.5 with Kubeflow Trainer v2. It is a rehearsal kit. Validate the image, runtime and network on your cluster before presenting.

## 1. Prepare a project

Use a dedicated project. You need oc, Python 3.10+, Podman, registry access, the torch-distributed ClusterTrainingRuntime, permission to create TrainingRuntimes and TrainJobs, two schedulable L40S nodes and an existing writable ReadWriteMany PVC (10 GiB recommended). Each trainer requests one exclusive GPU, 4 CPU cores and 16 GiB host RAM. Adjust any node taint tolerations and labels to match your environment. Avoid GPU time slicing for this comparison.

```bash
oc project
oc api-resources --api-group=trainer.kubeflow.org
oc get nodes -L nvidia.com/gpu.product
oc get pvc
oc get clustertrainingruntime torch-distributed -o json > source.json
python3 check.py
export IMAGE=quay.io/YOUR_ORG/l40s-router:v1
export PVC=YOUR_RWX_CLAIM
export GPU_PRODUCT=NVIDIA-L40S
# If the cluster uses Kueue, supply your existing LocalQueue name
# export QUEUE=YOUR_LOCAL_QUEUE
```

Stage Qwen/Qwen2.5-1.5B-Instruct once from an authorized workbench with the same PVC mounted. Replace the example mount directory with the workbench's actual path. Use a fresh qwen directory. For disconnected sites, copy an approved complete model snapshot into that directory. Keep the same weights for every run.

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir /path/to/claim/qwen
```

Training pods mount the root of that claim at /shared. Check that /shared/qwen/config.json, safetensors weights and tokenizer files will be present. The OpenShift project UID must be able to read the model and create adapter directories in /shared. Training uses local files only.

## 2. Build and inspect

The Containerfile extends the image in the installed runtime. It assumes an accessible Python pip environment. Use your software mirror if needed. The image build pins the existing PyTorch version and checks imports. Both workers need permission to pull your image.

```bash
BASE=$(python3 render.py base < source.json)
podman build --build-arg BASE="$BASE" -t "$IMAGE" -f Containerfile .
podman push "$IMAGE"
python3 render.py runtime < source.json > runtime.json
oc create --dry-run=server -f runtime.json -o yaml
oc create -f runtime.json
```

Review the dry run before creation. The new namespace-scoped runtime inherits the cluster template including its torch policy, then sets the training command, image, PVC, host identity, GPU selector and hard pod anti-affinity. The cluster runtime stays unchanged. If necessary add tolerations in runtime.json under the trainer pod spec before creation. The renderer expects the node replicated job and a node or trainer container. If the installed template differs, adapt the trainer() lookup. If only PyTorchJob is available, these manifests require Trainer v2.

## 3. Rehearse in order

Run each command separately. Wait until each job completes before starting the next. All runs use the same anti-affinity label. Simultaneous runs would compete for hosts.

```bash
python3 render.py probe | oc create -f -
oc get pods -l demo=l40s-router -o wide
oc get trainjobs
```

Check logs with `oc logs POD_NAME -c node` (use the actual container name if different). Both probe processes must report NCCL OK, sum=3 and two different OpenShift node names. The probe tests a collective, not bandwidth. Confirm the pods run on distinct machines if worker nodes are VMs. If Pending, inspect pod events, GPU quota, queue admission, labels, taints and PVC binding. If rendezvous hangs, check DNS, inter-pod network policy, rendezvous connectivity and NCCL's chosen interface. NCCL can open additional TCP connections between peers. A reachable master port alone is insufficient.

```bash
python3 render.py single | oc create -f -
# Wait for completion and save rank 0 logs, then run
python3 render.py dual | oc create -f -
# Optional, only with four distinct eligible nodes
# python3 render.py quad | oc create -f -
```

For each run, find the pods with `oc get pods -l demo=l40s-router -o wide`. Use `oc logs -f POD_NAME -c node` for live output. Save the entire rank 0 log after the run. For a rerun, first remove only that completed TrainJob by name. The rank 0 adapter directory on the PVC has a unique name per run.

## 4. Present the evidence

1. Show the base model predictions. CEDAR is the fictional queue for insufficient GPU capacity, MICA handles registry authentication, ORBIT handles volume binding, DELTA handles RAM exhaustion, EMBER handles expired certificates and FROST handles DNS. The prompt lists the codes without their meanings.
2. Show the two host names, NCCL sum and different first examples. PyTorch DDP keeps a complete frozen BF16 base model on each GPU. LoRA trains rank-16 query and value projection adapters. Each worker accumulates local gradients before the final backward pass synchronizes them. The optimizer runs on every rank. Global rank 0 saves the adapter.
3. Compare RESULT lines. Both jobs train on 2,560 deterministic synthetic examples for 80 optimizer updates. With 8 examples per GPU microbatch, accumulation is 4 on one GPU, 2 on two and 1 on four. Each update sees the same 32 examples across configurations. Training uses equal example weighting and masks prompt and padding tokens.
4. Divide dual examples per second by single examples per second to get speedup. Divide speedup by 2 for efficiency. Report the measured values. The timer excludes setup, evaluation, the first 10 warm-up updates, checkpoint writes and reporting between measurement windows. It includes gradient synchronization. Repeat runs if making performance claims and record end-to-end time separately. Short inputs and network latency can limit scaling.
5. Compare BASE and LORA exact matches on the same 12 held-out paraphrases. Inspect the actual predictions. These are synthetic variations of six intents. This shows how to learn a private mapping. Production accuracy and general incident diagnosis need independent evaluation.

## References

- [OpenShift AI 3.5, Kubeflow Trainer v2](https://docs.redhat.com/en/documentation/red_hat_openshift_ai/3.5/html/working_with_distributed_workloads/running-kubeflow-trainerv2_distributed-workloads)
- [PyTorch distributed data parallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- [Model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Hugging Face PEFT LoRA](https://huggingface.co/docs/peft/main/conceptual_guides/lora)
