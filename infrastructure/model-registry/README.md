# Model Registry example

Deploys an OpenShift AI **model registry** (`workshop-registry`) and registers
a model in it. The registered model is a scikit-learn RandomForest breast-cancer
classifier, exported to ONNX and stored in the in-cluster MinIO
(`infrastructure/minio/`).

```
model-registry-demo (data science project)          rhoai-model-registries
  Job register-model                                   ModelRegistry workshop-registry
   1. train RandomForest (hp-sweep's best params)        ├─ kube-rbac-proxy :8443 (+ HTTPS route)
   2. export ONNX ───────────► MinIO s3://models/        ├─ REST API
   3. register via model-registry client ──────────────► └─ PostgreSQL (operator-generated, 5Gi PVC)
```

## Files

| File | Purpose |
|------|---------|
| `00-enable-aihub.yaml` | Merge patch for the DataScienceCluster that turns on the `aiHub` component. In RHOAI 3.6, this is where the model registry operator lives. Registry instances go in `rhoai-model-registries`. |
| `01-model-registry.yaml` | The `ModelRegistry` CR. The operator provisions PostgreSQL, and a kube-rbac-proxy plus route expose the REST API over HTTPS with OpenShift token auth. |
| `register-model/job.yaml` | The `model-registry-demo` project, its service account, a RoleBinding to the registry's user role, a NetworkPolicy (see below), the MinIO S3 connection, and the Job. |
| `register-model/register_model.py` | Trains the model, uploads `model.onnx`, and registers it. Safe to re-run: if the version already exists, it is not registered again. |
| `register-model/kustomization.yaml` | Builds the script ConfigMap from `register_model.py`. |

## Deploy

```bash
# 1. Enable the model registry component (cluster-admin, once)
oc patch datasciencecluster default-dsc --type merge \
  --patch-file infrastructure/model-registry/00-enable-aihub.yaml
oc get crd modelregistries.modelregistry.opendatahub.io   # appears within a minute

# 2. Create the registry
oc apply -f infrastructure/model-registry/01-model-registry.yaml
oc wait --for=condition=Available modelregistry/workshop-registry -n rhoai-model-registries --timeout=5m

# 3. Train, upload and register the model (needs MinIO from infrastructure/minio)
oc apply -k infrastructure/model-registry/register-model/
oc wait --for=condition=complete job/register-model -n model-registry-demo --timeout=10m
oc logs -n model-registry-demo job/register-model
```

Expected last lines of the log:

```
uploaded s3://models/breast-cancer-rf/v1/model.onnx
registered model id=1
version id=2 state=ModelVersionState.LIVE uri=s3://models/breast-cancer-rf/v1?endpoint=...
```

To re-run the Job, `oc delete job register-model -n model-registry-demo` and
apply again. To register a new version, change `MODEL_VERSION` in `job.yaml`.

## What gets registered

| Field | Value |
|-------|-------|
| Model | `breast-cancer-rf` (owner `ai-training-workshop`) |
| Version | `v1`, with metadata: framework, algorithm, dataset, `n_estimators=200`, `max_depth=8`, `min_samples_split=2`, `test_accuracy≈0.956` |
| Artifact | `s3://models/breast-cancer-rf/v1`, format `onnx` / `1`, storage key `minio-models` (the project's S3 connection), path `breast-cancer-rf/v1` |

The ONNX export was checked against scikit-learn: predicted labels are
identical, and probabilities differ by less than 1e-6.

## Browsing it

- **Dashboard:** the OpenShift AI dashboard's model registry page (under
  AI hub) → *Workshop registry*.
  From there, **Deploy** can serve the version with OpenVINO Model Server
  using the `minio-models` connection in `model-registry-demo`.
- **REST API**, with your OpenShift token:

  ```bash
  R=https://$(oc get route workshop-registry-https -n rhoai-model-registries -o jsonpath='{.spec.host}')/api/model_registry/v1alpha3
  curl -sk -H "Authorization: Bearer $(oc whoami -t)" $R/registered_models
  ```

- **Python** (from a workbench or a laptop):

  ```python
  from model_registry import ModelRegistry
  registry = ModelRegistry("https://<route host>", 443, author="me", user_token="<token>")
  registry.get_model_artifact("breast-cancer-rf", "v1").uri
  ```

## Access control

- **Who can call the API:** kube-rbac-proxy allows callers that can `get` the
  `workshop-registry` service in `rhoai-model-registries`. The operator creates
  the Role `registry-user-workshop-registry` for that, and binds it to the
  group `workshop-registry-users`. To give people access, add them to that
  group. `job.yaml` binds the Job's service account to the role directly.
- **Network access:** the operator's NetworkPolicy only lets the OpenShift
  router reach the registry pod, so in-cluster clients normally go through the
  route. `job.yaml` adds a NetworkPolicy that lets `model-registry-demo` call
  `workshop-registry.rhoai-model-registries.svc:8443` directly. That way TLS
  is verified against the service CA. To let another project in, add a
  similar policy.

## Notes and caveats

- The operator-generated PostgreSQL is for demos. For anything you want to
  keep, point `spec.postgres` (or `spec.mysql`) at a managed database.
- The S3 credentials in `job.yaml` are MinIO's demo defaults, the same ones as
  in `infrastructure/minio/minio.yaml`.
- The Job installs its Python packages at start-up (needs PyPI access).
  `skl2onnx` must be ≥ 1.21 with `onnx` 1.24: older versions fail on
  scikit-learn 1.5's tree ensembles (`Expected an int, got a boolean`).
