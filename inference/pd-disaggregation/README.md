# Prefill/Decode Disaggregation Demo (llm-d on OpenShift AI)

Compares two `LLMInferenceService` deployments of the same model on the **same
2 GPUs** (NVIDIA L40S, no RDMA between nodes):

| Manifest | Layout | What runs on each GPU |
|---|---|---|
| `llmisvc-aggregated.yaml` | 2 ordinary vLLM replicas | prefill **and** decode, batched together |
| `llmisvc-disaggregated.yaml` | 1 prefill pod + 1 decode pod | prefill only / decode only, KV cache sent over NIXL |

## What to expect, and why

**Inter-token latency (ITL): disaggregated wins, mostly at the tail (p90/p99).**
In an aggregated replica, a new prompt's prefill shares engine steps with the
requests that are already streaming. A 3000-token prefill on a 7B model takes
roughly a few hundred ms on an L40S, while a normal decode step takes ~20–30 ms.
So every streaming request gets a "hiccup" each time a new prompt lands on its
replica. The median ITL barely moves, but p90/p99 ITL go up a lot. In the
disaggregated layout the decode GPU never runs a prefill, so its step time stays
flat.

**Time to first token (TTFT): disaggregated is worse.** Every request now pays for:
- an extra hop (decode sidecar → prefill pod), and
- moving the KV cache from the prefill GPU to the decode GPU. With no RDMA,
  NIXL/UCX uses TCP and copies through host memory: ~3000 tokens × ~56 KiB ≈ 170 MB
  per request, which costs from a hundred ms to several hundred ms depending on
  the NIC.

**"Does the KV cache exist in both places? Doesn't it keep getting re-fetched?"**
The copy happens **once per request**, not once per token. The prefill pod
computes the prompt's KV cache, and the decode pod pulls it once over NIXL.
From then on, the decode pod appends each new token's KV to its own copy in
its own GPU memory, until the request finishes. Nothing is reset or re-fetched
mid-generation. So the transfer cost lands in **TTFT**.

System-wide, transfers *are* continuous: one per arriving request (at 2 req/s ×
3000 tokens that's ~340 MB/s, about 2.7 Gbit/s). That can still leak into ITL
in three second-order ways, which the benchmark will show:
- **CPU / PCIe contention.** Without GPUDirect RDMA, UCX copies through host
  memory. Those copies compete with the vLLM engine process for CPU and with the
  decode GPU for PCIe. vLLM pulls the KV asynchronously (the running batch
  doesn't wait), so this should only cause small jitter.
- **Network saturation.** If arrivals × KV size exceed the NIC bandwidth,
  transfers queue up. That hurts TTFT badly, but still not ITL.
- **Decode-side preemption.** If the decode pod runs out of KV memory, vLLM
  evicts a request and *recomputes* it locally. That is a prefill on the decode
  GPU, which does hurt ITL. On a 48 GB L40S with a 7B model there is room for
  hundreds of thousands of tokens, so this shouldn't happen at these rates.
  Watch `vllm:num_preemptions_total` on the decode pod to be sure.

**Throughput / saturation: disaggregated saturates earlier on this workload.**
1P:1D has half the prefill capacity of 2 aggregated replicas. As the request
rate rises, the single prefill pod becomes the bottleneck and TTFT climbs
steeply, while ITL stays good. That is the honest trade-off to show: P/D buys
smooth token streaming at the cost of TTFT and prefill capacity. With fast
interconnects and tuned P:D ratios the TTFT cost shrinks; here it won't.

**When you will *not* see a difference:** short prompts (a few hundred tokens),
or very light load (no prefill overlaps a decode). Prompt length and arrival
rate are the two knobs that create the interference.

## Prerequisites

Tested on OpenShift AI **3.6** (KServe `serving.kserve.io/v1alpha2`, vLLM 0.31
RHAI build) with 3 nodes × 1 NVIDIA L40S and no RDMA.

- The llm-d / Distributed Inference stack enabled (`LLMInferenceService` CRD present).
- The inference Gateway `openshift-ingress/openshift-ai-inference`, which every
  `LLMInferenceService` route attaches to. Without it the service stays
  `RefsInvalid`. If it doesn't exist, a cluster admin applies `gateway.yaml`:
  plain HTTP, in-cluster only (ClusterIP), accepting routes from all namespaces.
- An RWX StorageClass for the shared model volume (`nfs` here).
- 2 free GPUs to run one deployment at a time (4 to run both at once).
- Internet access once, for the model download.

## Running

Deploy **one at a time** (2 GPUs each), run the **same** sweep against each,
then compare:

```bash
cd inference/pd-disaggregation
oc apply -f gateway.yaml                     # only if the gateway is missing (cluster-admin)
oc apply -f 00-namespace.yaml

# 0. Download the model once to the shared NFS PVC (~5 min)
oc apply -f 01-model-pvc.yaml
oc wait job/download-qwen -n pd-demo --for=condition=Complete --timeout=30m

# 1. Baseline: 2 aggregated replicas
oc apply -f llmisvc-aggregated.yaml
oc wait llminferenceservice/qwen-aggregated -n pd-demo --for=condition=Ready --timeout=30m
./run-benchmark.sh qwen-aggregated           # -> results/qwen-aggregated.log
oc delete -f llmisvc-aggregated.yaml

# 2. 1 prefill + 1 decode
oc apply -f llmisvc-disaggregated.yaml
oc wait llminferenceservice/qwen-disaggregated -n pd-demo --for=condition=Ready --timeout=30m
./run-benchmark.sh qwen-disaggregated        # -> results/qwen-disaggregated.log

# 3. Side-by-side tables, one per prompt length
python3 compare.py results/qwen-aggregated.log results/qwen-disaggregated.log
```

Each deployment takes ~5–6 min to become Ready: about 4 min to read the 15 GB
of weights from NFS, then torch.compile and CUDA graph capture. The weights stay
on the PVC, so redeploying never downloads them again. The benchmark Job mounts
the same PVC (read-only) for the tokenizer, and runs on a non-GPU node so it
doesn't steal CPU from the vLLM engines.

The default sweep is prompt lengths `1000 3000 6000` × rates `0.5 1 1.5 2 2.5`
req/s, 120 requests per point. That's about 30 min per deployment. Override with
`INPUT_LENS`, `RATES` and `NUM_PROMPTS`, using the **same** values for both runs.
Both runs use `--seed 42`, so both deployments get the identical request stream.

## Reading the comparison

`compare.py` prints, per prompt length and rate: ITL p50/p90/p99, TTFT p50, and
completed req/s for each side. It marks the rows where disaggregated has the
lower p99 ITL, and ends with a list of those winning points.

| Metric | Expected |
|---|---|
| **P99 / P90 ITL** | lower for disaggregated, increasingly so with longer prompts and higher rates (the headline) |
| Median ITL | about the same |
| TTFT p50 | higher for disaggregated (prefill hop + KV transfer over TCP) |
| Completed req/s | if one side falls well below the offered rate, it is saturated; latencies there mostly measure queueing |

Where to look for the wins: long prompts at moderate-to-busy rates, before the
single prefill pod saturates. Expect no win at 1000 tokens / low rate (little
overlap). At 6000 tokens / high rate, expect the prefill pod or the network to
saturate first.

You can see the same thing server-side in Prometheus with the vLLM histogram
`vllm:inter_token_latency_seconds` (older vLLM: `vllm:time_per_output_token_seconds`).
For the disaggregated deployment, look at the decode pod only.

## Check that disaggregation is actually happening

A misconfigured setup quietly decodes *and* prefills on the decode pod, which
makes the comparison meaningless. Check:

```bash
oc get pods -n pd-demo -o wide                  # 1 prefill + 1 decode pod, on which nodes
oc logs -n pd-demo <decode-pod> -c main | grep -i -E 'kv-transfer|nixl'
oc logs -n pd-demo <prefill-pod> -c main | grep -i -E 'kv-transfer|nixl'
```

- Both pods should log `enabling NixlConnector` (`kv_producer` on prefill,
  `kv_consumer` on decode).
- During the benchmark the **prefill** pod's logs should show the prompt
  throughput, and the decode pod's prompt throughput should stay near zero.
- If the two pods land on the **same node**, NIXL can use PCIe/CUDA IPC instead
  of TCP, and the run no longer represents the "slow network" case. With one GPU
  per node this can't happen.

## Knobs worth showing

- `--max-num-batched-tokens` (in `VLLM_ADDITIONAL_ARGS`, identical in both files):
  the chunked-prefill budget. 4096 lets a whole 3000-token prompt run in one
  step, which gives the biggest ITL spikes in the aggregated case. Dropping it to
  512 in the aggregated deployment is vLLM's in-engine answer to the same
  problem. ITL tails shrink, and prefill (TTFT) gets slower. It's a good
  follow-up to P/D.
- `INPUT_LENS` / `RATES` / `NUM_PROMPTS` (environment variables of `run-benchmark.sh`), and `OUTPUT_LEN` in `benchmark-job.yaml`.
- `UCX_TLS` env on both pods (e.g. `tcp,cuda_copy`) if UCX fails to pick a
  transport on your network. By default UCX auto-detects and falls back to TCP.

## Verified on the cluster (RHOAI 3.6)

- Only `v1alpha2` is served, so the manifests use it.
- `security.opendatahub.io/enable-auth: "false"` works: the endpoint answers
  without a token.
- The RHOAI P/D scheduler preset (`kserve-config-llm-scheduler-eppconfig-default-pd`)
  uses `always-disagg-pd-decider`: every request goes through the prefill pod,
  with no prompt-length threshold.
- The serving image reads `VLLM_ADDITIONAL_ARGS`, and the controller injects
  the NIXL connector when `spec.prefill` is set.
- The RHAI vLLM image runs offline, so the benchmark loads its tokenizer from the
  model PVC instead of Hugging Face.
