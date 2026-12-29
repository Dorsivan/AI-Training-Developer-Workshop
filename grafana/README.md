# Grafana for vLLM metrics

A standalone Grafana in the `grafana` namespace. It reads OpenShift's built-in
monitoring stack through **thanos-querier**, so it sees both platform metrics
(e.g. the NVIDIA DCGM exporter) and user-workload metrics (vLLM engines scraped
through the PodMonitors KServe creates). It comes with the
**vLLM on OpenShift AI** dashboard (`vllm-dashboard.json`) already
provisioned.

```
Grafana (ns grafana) ──Bearer SA token──► thanos-querier.openshift-monitoring:9091
                                              ├─ prometheus-k8s            (DCGM GPU metrics)
                                              └─ prometheus-user-workload  (vllm:* metrics)
```

## Files

| File | Purpose |
|------|---------|
| `grafana.yaml` | Namespace, ServiceAccount + `cluster-monitoring-view` binding, long-lived SA token, service-CA bundle, datasource and dashboard provisioning, Deployment, Service and Route. |
| `kustomization.yaml` | Bundles `grafana.yaml` and generates the dashboard ConfigMap from `vllm-dashboard.json`. Editing the JSON changes the ConfigMap's hash suffix, which rolls the pod. |
| `vllm-dashboard.json` | The dashboard: load, throughput, TTFT / ITL / end-to-end latency, request phases, request sizes, KV/prefix cache, preemptions, and GPU utilization and memory. |

## Prerequisites

- User workload monitoring is turned on (see
  [`infrastructure/monitoring/`](../infrastructure/monitoring/)). Without it,
  there are no `vllm:*` metrics.
- cluster-admin, for the `ClusterRoleBinding`.

## Deploy

```bash
oc create namespace grafana
oc create secret generic grafana-admin -n grafana \
  --from-literal=password="$(openssl rand -base64 18)"
oc apply -k grafana/
oc rollout status deploy/grafana -n grafana
```

The admin password is kept out of git on purpose. To get the URL and the
credentials:

```bash
echo "https://$(oc get route grafana -n grafana -o jsonpath='{.spec.host}')"
echo "admin / $(oc get secret grafana-admin -n grafana -o jsonpath='{.data.password}' | base64 -d)"
```

The vLLM dashboard is set as the home dashboard. It is also listed under
**Dashboards → Workshop**.

## Using the dashboard

- **Namespace / Model / Pod**: these variables are filled from
  `vllm:num_requests_running`. They only list models that reported metrics in
  the selected time range, so if a dropdown is empty, widen the range or
  deploy a model.
- Rate and latency panels only show data while requests are flowing. An idle
  model shows only the gauges (running/waiting requests, KV cache, GPU
  memory).
- **Queue / prefill p50–p99 panels**: vLLM's histogram buckets are coarse at
  the low end (for example, the first queue-time bucket is 0–0.3 s). Sub-bucket
  latencies therefore come out as interpolated values like 0.15 s, and queue
  and prefill can show identical quantiles. For small values, trust the
  **mean** series, which comes from `_sum / _count`.

## Changes made to the dashboard for this cluster

The GPU Operator's DCGM exporter here publishes metric names with unit
suffixes: `DCGM_FI_DEV_GPU_UTIL_RATIO` (0–1) and `DCGM_FI_DEV_FB_USED_BYTES`.
The original panels queried `DCGM_FI_DEV_GPU_UTIL` (0–100) and
`DCGM_FI_DEV_FB_USED` (MiB), which returned nothing. Both GPU panels now query
the new names and keep the old ones as an `or` fallback, and GPU memory is
shown in bytes. The vLLM panels already fall back between old and new vLLM
metric names (`gpu_cache_usage_perc` → `kv_cache_usage_perc`, etc.).

## Notes

- Grafana runs on the **infra nodes**. It used to run on a GPU worker that
  also runs image builds, which keep that node's disk 99% busy at about 2 s
  per write. That stalled Grafana's SQLite store: `/api/health` returned 503
  or timed out, the liveness probe killed the pod, and restarts died in
  alerting warm-up. On the infra nodes a cold start takes 15–35 s. The probes
  also tolerate brief stalls now (a startup probe, 5 s timeouts), and SQLite
  runs in WAL mode.

- Grafana state (users, ad-hoc edits) is stored in an `emptyDir` and is lost
  when the pod restarts. The datasource and dashboard are re-provisioned from
  the ConfigMaps. Provisioned dashboards can't be saved from the UI; edit
  `vllm-dashboard.json` and run `oc apply -k grafana/` again.
- The datasource verifies the thanos-querier certificate against the
  OpenShift service CA (injected into the `grafana-service-ca` ConfigMap).
- To remove everything: `oc delete -k grafana/ && oc delete secret grafana-admin -n grafana`.
  Deleting the namespace removes the secret too.
