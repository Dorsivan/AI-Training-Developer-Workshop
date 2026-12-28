#!/usr/bin/env bash
# Run the load sweep against one LLMInferenceService and save the log locally.
#
# Usage:
#   ./run-benchmark.sh qwen-aggregated       # -> results/qwen-aggregated.log
#   ./run-benchmark.sh qwen-disaggregated    # -> results/qwen-disaggregated.log
#   python3 compare.py results/qwen-aggregated.log results/qwen-disaggregated.log
#
# Optional environment overrides (use the SAME values for both deployments):
#   NAMESPACE    (default: pd-demo)
#   INPUT_LENS   prompt lengths in tokens (default: "1000 3000 6000")
#   RATES        request rates in req/s   (default: "0.5 1 1.5 2 2.5")
#   NUM_PROMPTS  requests per point       (default: 120)
#   SEED_BASE    prompt seed base         (default: 42). Use a new value when
#                re-running against pods that are still up: their prefix cache
#                already holds the previous run's prompts.
#   TARGET_URL   skip the lookup and hit this base URL instead of .status.url
set -euo pipefail

NAME="${1:?usage: $0 <llminferenceservice-name>}"
NS="${NAMESPACE:-pd-demo}"
INPUT_LENS="${INPUT_LENS:-1000 3000 6000}"
RATES="${RATES:-0.5 1 1.5 2 2.5}"
NUM_PROMPTS="${NUM_PROMPTS:-120}"
SEED_BASE="${SEED_BASE:-42}"
DIR="$(cd "$(dirname "$0")" && pwd)"
LOG="$DIR/results/$NAME.log"

URL="${TARGET_URL:-$(oc get llminferenceservice "$NAME" -n "$NS" -o jsonpath='{.status.url}')}"
if [[ -z "$URL" ]]; then
  echo "LLMInferenceService $NS/$NAME has no .status.url yet - is it Ready?" >&2
  exit 1
fi
echo "Benchmarking $NS/$NAME at $URL"
echo "  input lengths: $INPUT_LENS | rates: $RATES | $NUM_PROMPTS prompts per point"

oc delete job "bench-$NAME" -n "$NS" --ignore-not-found --wait=true
sed -e "s|__NAME__|$NAME|g" \
    -e "s|__TARGET_URL__|$URL|g" \
    -e "s|__INPUT_LENS__|$INPUT_LENS|g" \
    -e "s|__RATES__|$RATES|g" \
    -e "s|__NUM_PROMPTS__|$NUM_PROMPTS|g" \
    -e "s|__SEED_BASE__|$SEED_BASE|g" \
    "$DIR/benchmark-job.yaml" | oc apply -n "$NS" -f -

# The vLLM image is large; the first pull can take a while.
oc wait pod -n "$NS" -l "job-name=bench-$NAME" --for=condition=Ready --timeout=900s

mkdir -p "$DIR/results"
# Live view. Long log streams can drop (e.g. "http2: client connection lost"),
# so don't trust this copy; the full log is re-fetched once the Job is done.
oc logs -n "$NS" -f "job/bench-$NAME" || echo "(log stream dropped; the Job keeps running)"

oc wait job "bench-$NAME" -n "$NS" --for=condition=Complete --timeout=4h
oc logs -n "$NS" "job/bench-$NAME" > "$LOG"
echo "Saved full log to $LOG ($(grep -c RESULT_JSON "$LOG") result points)"
