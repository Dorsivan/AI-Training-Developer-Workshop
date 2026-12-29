"""Train a small model, upload it to S3 (MinIO) and register it in the model registry.

Runs as the Job in job.yaml. Configuration comes from the environment:
  AWS_*                  - S3 connection (from the data connection secret)
  REGISTRY_URL           - https://<registry service>, port in REGISTRY_PORT
  MODEL_NAME / MODEL_VERSION
The service account token is used for kube-rbac-proxy, and the OpenShift
service CA is used to verify the registry's certificate.
"""
import io
import os

import boto3
from botocore.config import Config
from model_registry import ModelRegistry, utils
from model_registry.exceptions import StoreError
from skl2onnx import to_onnx
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MODEL_NAME = os.environ["MODEL_NAME"]
MODEL_VERSION = os.environ["MODEL_VERSION"]
BUCKET = os.environ["AWS_S3_BUCKET"]
ENDPOINT = os.environ["AWS_S3_ENDPOINT"]
REGION = os.environ["AWS_DEFAULT_REGION"]
PREFIX = f"{MODEL_NAME}/{MODEL_VERSION}"
SA = "/var/run/secrets/kubernetes.io/serviceaccount"

# 1. Train: the best configuration found by hp-sweep's default grid.
x, y = load_breast_cancer(return_X_y=True)
x = x.astype("float32")
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
params = {"n_estimators": 200, "max_depth": 8, "min_samples_split": 2}
model = RandomForestClassifier(**params, random_state=42).fit(x_train, y_train)
accuracy = float(accuracy_score(y_test, model.predict(x_test)))
print(f"test accuracy: {accuracy:.4f}")

# 2. Export to ONNX (servable by OpenVINO Model Server on OpenShift AI).
onnx_model = to_onnx(model, x_train[:1], options={id(model): {"zipmap": False}})

# 3. Upload. The bundled MinIO release predates S3 checksum headers, so only
#    send checksums when the API requires them.
s3 = boto3.client(
    "s3", endpoint_url=ENDPOINT, region_name=REGION,
    config=Config(request_checksum_calculation="when_required",
                  response_checksum_validation="when_required"),
)
if BUCKET not in [b["Name"] for b in s3.list_buckets()["Buckets"]]:
    s3.create_bucket(Bucket=BUCKET)
s3.upload_fileobj(io.BytesIO(onnx_model.SerializeToString()), BUCKET, f"{PREFIX}/model.onnx")
print(f"uploaded s3://{BUCKET}/{PREFIX}/model.onnx")

# 4. Register.
registry = ModelRegistry(
    os.environ["REGISTRY_URL"], int(os.environ["REGISTRY_PORT"]),
    author="model-registry-demo job",
    user_token=open(f"{SA}/token").read().strip(),
    custom_ca=f"{SA}/service-ca.crt",
)
def version_exists():
    # get_model_version raises StoreError when the model itself is missing.
    try:
        return registry.get_model_version(MODEL_NAME, MODEL_VERSION) is not None
    except StoreError:
        return False


if version_exists():
    print(f"{MODEL_NAME} {MODEL_VERSION} is already registered, nothing to do")
else:
    registered = registry.register_model(
        MODEL_NAME,
        utils.s3_uri_from(PREFIX, BUCKET, endpoint=ENDPOINT, region=REGION),
        model_format_name="onnx",
        model_format_version="1",
        version=MODEL_VERSION,
        storage_key=os.environ["CONNECTION_NAME"],
        storage_path=PREFIX,
        version_description="Trained with the best hp-sweep grid configuration",
        owner="ai-training-workshop",
        metadata={"framework": "scikit-learn", "algorithm": "RandomForestClassifier",
                  "test_accuracy": accuracy, "dataset": "sklearn breast_cancer",
                  **{k: str(v) for k, v in params.items()}},
    )
    print(f"registered model id={registered.id}")

version = registry.get_model_version(MODEL_NAME, MODEL_VERSION)
artifact = registry.get_model_artifact(MODEL_NAME, MODEL_VERSION)
print(f"version id={version.id} state={version.state} uri={artifact.uri}")
