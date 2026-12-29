# Distributed Training with FSDP and Kubeflow Trainer

Multi-node LLM training on **OpenShift AI** using **PyTorch FSDP2**
(`fully_shard`), launched as a Kubeflow Trainer v2 `TrainJob`. The example
trains a Llama-architecture causal LM across 2 nodes × 1 GPU, writes sharded
checkpoints to shared NFS storage, and shows how to resume from a checkpoint.

By default it runs as a **smoke test** with a tiny random-init Llama
(2 layers, hidden size 128) on synthetic tokens. It needs no model download
and no dataset. You can point it at a real pretrained Llama and a tokenized
corpus with two environment variables.

## How it works

```
TrainJob (trainer.kubeflow.org/v1alpha1, runtime: torch-distributed)
 ├─ node-0 pod ── torchrun ── train_fsdp.py (rank 0) ─┐
 └─ node-1 pod ── torchrun ── train_fsdp.py (rank 1) ─┴─ NCCL ── /shared (RWX PVC)
                                                              ├─ checkpoints/<run>/step-NNNNNN/
                                                              ├─ models/   (optional)
                                                              └─ data/     (optional)
```

1. **Distributed setup**: `torchrun` (configured by the `torch-distributed`
   ClusterTrainingRuntime) sets the rank and world-size variables. Each process
   binds to its GPU and joins an NCCL process group. BF16-capable GPUs are
   required.
2. **Meta-device model + FSDP sharding**: the model is built on the `meta`
   device, so no memory is allocated. Each decoder layer and then the whole
   model are wrapped with `fully_shard`, and `to_empty()` allocates only this
   rank's shard on the GPU. Mixed precision uses BF16 for compute and FP32 for
   gradient reduction.
3. **Weight initialization** (fresh start only): rank 0 loads the full state
   dict on CPU, from `MODEL_DIR` or random init. `set_model_state_dict(...,
   broadcast_from_rank0=True)` then sends each rank its shard.
4. **Training**: AdamW (lr 2e-5), gradient checkpointing, a
   `DistributedSampler` so ranks read disjoint data, and next-token-prediction
   loss. If any rank gets a non-finite loss, the run aborts. Rank 0 logs the
   loss averaged across ranks.
5. **Checkpointing**: every `SAVE_EVERY` steps and at the last step,
   `torch.distributed.checkpoint` (DCP) saves model, optimizer and step. Each
   rank writes its own shard. After all ranks finish, rank 0 writes a
   `complete.json` marker. Checkpoints without the marker are never resumed,
   and an existing checkpoint directory is never overwritten.
6. **Resume contract**: `complete.json` records `world_size`, `seed`,
   `batch_size`, `seq_len`, `model_dir` and `token_file`. Resuming with a
   different value for any of these fails, instead of silently corrupting the
   data order or the sharding.

## Files

| File | Purpose |
|------|---------|
| `train_fsdp.py` | The training script (FSDP2, DCP checkpointing, resume). |
| `Containerfile` | Builds the training image on `quay.io/modh/training:py312-cuda128-torch280` (PyTorch 2.8, CUDA 12.8). The build checks the torch version and that the FSDP2 APIs are present. |
| `requirements-training.txt` | Pinned `transformers`, `accelerate`, `safetensors` and `numpy` added to the base image. |
| `storage.yaml` | `training-shared` PVC: 10Gi, `ReadWriteMany`, `nfs` StorageClass. Every node mounts it at `/shared`. |
| `trainjob.yaml` | `fsdp-smoke`: 40 steps, checkpoints every 20 steps to `/shared/checkpoints/smoke-001`. |
| `resume.yaml` | `fsdp-resume`: loads `smoke-001/step-000040`, continues to step 80, and writes to `/shared/checkpoints/smoke-002`. |
| `stage_model.py` | Optional. Downloads a Hugging Face model (config, safetensors, tokenizer) to shared storage. |
| `prepare_tokens.py` | Optional. Tokenizes `training.txt` into `/shared/data/train_tokens.npy` with shape `[blocks, 128]`. |

## Prerequisites

- OpenShift AI with **Kubeflow Trainer v2**: the `TrainJob` CRD and the
  `torch-distributed` ClusterTrainingRuntime. See
  [`pipelines/kueue-gpu-demo/README.md`](../pipelines/kueue-gpu-demo/README.md#1-kubeflow-training-operator-v2-trainjob-crd)
  for install steps.
- A `ReadWriteMany` StorageClass named `nfs` (see
  [`infrastructure/nfs-server/`](../infrastructure/nfs-server/)).
- **2 BF16-capable NVIDIA GPUs on 2 different nodes.** The TrainJobs use a
  required pod anti-affinity on `kubernetes.io/hostname`, so the two pods
  never land on the same node. That way the run actually tests inter-node
  NCCL.

## Running the smoke test

### 1. Create the namespace and shared storage

```bash
oc new-project distributed-training
oc apply -f distributed-training/storage.yaml
```

### 2. Build the training image in the internal registry

```bash
cd distributed-training
oc new-build --name fsdp-training --strategy docker --binary -n distributed-training
oc start-build fsdp-training --from-dir=. --follow -n distributed-training
oc tag distributed-training/fsdp-training:latest distributed-training/fsdp-training:v1
```

The TrainJobs reference
`image-registry.openshift-image-registry.svc:5000/distributed-training/fsdp-training:v1`.
If you push the image somewhere else, update `trainer.image` in both YAMLs.

### 3. Launch the TrainJob

```bash
oc apply -f trainjob.yaml
oc get trainjob fsdp-smoke -n distributed-training -w
oc get pods -n distributed-training -l training.example.com/job=fsdp-smoke -o wide
```

Follow rank 0's logs:

```bash
oc logs -n distributed-training -f \
  $(oc get pods -n distributed-training -l training.example.com/job=fsdp-smoke -o name | head -1)
```

Expected output: one JSON line per rank (`rank`, `world_size: 2`, `host`),
NCCL init messages (`NCCL_DEBUG=INFO`), then `step=N global_mean_loss=...`
up to `step=40`, then `rank=X completed steps=40`.

Checkpoints are written to:

```
/shared/checkpoints/smoke-001/step-000020/   (+ complete.json)
/shared/checkpoints/smoke-001/step-000040/   (+ complete.json)
```

### 4. Resume from a checkpoint

```bash
oc apply -f resume.yaml
```

`fsdp-resume` loads `smoke-001/step-000040`, skips the batches it has already
trained on, trains steps 41 to 80, and saves to a **new** directory
(`smoke-002`). It has to use the same world size (2 × 1 GPU), seed, batch
size, `SEQ_LEN`, `MODEL_DIR` and `TOKEN_FILE` as the original run. `STEPS`
and `CHECKPOINT_DIR` may change.

## Training a real pretrained model (optional)

1. **Stage the model** to shared storage from any pod that mounts
   `training-shared` at `/shared`. For gated models, set `HF_TOKEN`.

   ```bash
   STAGE_MODEL_ID=meta-llama/Llama-3.2-1B \
   STAGE_MODEL_REVISION=main \
   STAGE_MODEL_DEST=/shared/models/llama-approved \
   python stage_model.py
   ```

2. **Tokenize the corpus**: put your text in `training.txt` in the working
   directory, then run `python prepare_tokens.py`. It reads the tokenizer from
   `/shared/models/llama-approved` and writes
   `/shared/data/train_tokens.npy`. The block length is fixed at 128 in the
   script and must equal `SEQ_LEN`.

3. **Add to the TrainJob `env`:**

   ```yaml
   - name: MODEL_DIR
     value: /shared/models/llama-approved
   - name: TOKEN_FILE
     value: /shared/data/train_tokens.npy
   ```

   Set both or neither. Only **untied-embedding** Llama models are supported
   (`tie_word_embeddings: false`). Increase `resourcesPerNode` memory to fit
   the model, since rank 0 loads the full FP32 state dict on CPU.

## Environment variables (`train_fsdp.py`)

| Variable | Default | Description |
|----------|---------|-------------|
| `CHECKPOINT_DIR` | *(required)* | Where step checkpoints are written. Use a new directory per run. |
| `STEPS` | `40` | Total number of steps. Must be ≤ the number of batches in one epoch. |
| `SAVE_EVERY` | `20` | Checkpoint interval in steps. The last step is always saved. |
| `SEQ_LEN` | `128` | Tokens per sample. Must match the token file's block length. |
| `BATCH_SIZE` | `1` | Per-rank batch size. |
| `SEED` | `42` | Seed for model init, sampler shuffling and per-step RNG. |
| `RESUME_FROM` | `""` | Path to a `step-NNNNNN` directory that contains `complete.json`. |
| `MODEL_DIR` | `""` | Pretrained Llama directory. If empty, a tiny random-init model is used. |
| `TOKEN_FILE` | `""` | `.npy` int array of shape `[samples, SEQ_LEN]`. If empty, synthetic tokens are used (4096 samples). |

The TrainJobs also set `NCCL_DEBUG=INFO` and `OMP_NUM_THREADS=1`, and mount a
2Gi memory-backed `/dev/shm` for NCCL.

## Troubleshooting

| Symptom | Likely cause |
|---------|--------------|
| A pod stays `Pending` | Fewer than 2 nodes have a free GPU. The anti-affinity rule needs two separate hosts. Check `oc describe pod`. |
| `FileExistsError: Use a new checkpoint directory` | `CHECKPOINT_DIR` already has that step from an earlier run. Change the directory or delete the old one. |
| `Resume requires the same data, paths, topology...` | The resume job's world size, seed, batch size, `SEQ_LEN`, `MODEL_DIR` or `TOKEN_FILE` is different from the checkpoint's contract. |
| `Checkpoint lacks complete.json` | The save was interrupted. Resume from an earlier step. |
| `Require checkpoint step < STEPS <= batches in one epoch` | `STEPS` is larger than `samples / (world_size × BATCH_SIZE)`, or the checkpoint has already reached `STEPS`. |
| `This example requires BF16-capable NVIDIA GPUs` | The GPU is older than Ampere. |

## Notes

- These TrainJobs carry no `kueue.x-k8s.io/queue-name` label, so Kueue does
  not manage them. To put them under GPU quota, add the label to `metadata`
  (see `pipelines/kueue-gpu-demo/`).
- To scale out, change `numNodes` and/or `numProcPerNode`. Because the world
  size is part of the resume contract, a checkpoint can only be resumed with
  the same topology it was saved with.
