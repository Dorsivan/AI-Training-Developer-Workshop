#!/usr/bin/env bash
#
# Kueue GPU Borrowing & Reclaim Demo (3x NVIDIA L40S, 1 GPU per node)
#
# Demonstrates with batch/v1 Jobs (not bare pods) that Kueue can:
#   1. Let a team borrow idle GPUs beyond its guaranteed quota (over-quota)
#   2. Reclaim guaranteed GPUs for the owning team by preempting borrowers
#   3. Hold back requests that exceed the team's quota while the cohort is full
#   4. Re-admit suspended jobs automatically as GPUs free up
#
# Cluster setup (infrastructure/kueue/):
#   - team-a-cluster-queue: nominalQuota=2 GPU, borrowingLimit=1
#   - team-b-cluster-queue: nominalQuota=1 GPU, borrowingLimit=2
#   - Both in gpu-cohort, reclaimWithinCohort=Any, GPUs on gpu-flavor
#   - No GPUs held by workloads outside Kueue
#
# Timeline:
#   Step 1  team-b submits 3 jobs -> all admitted (1 own + 2 borrowed)
#   Step 2  team-a submits 3 jobs -> Kueue preempts (suspends) team-b's 2
#           borrowed jobs; team-a runs 2 (its guarantee), team-a-3 stays
#           pending (it would have to borrow team-b's only GPU)
#   Step 3  as jobs finish, Kueue re-admits the suspended/pending jobs
#
# Every job uses the same template (team-a-job-1.yaml) with 1 GPU each.
# The first run on a node pulls a large CUDA image and can take several minutes.
#
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN_DURATION="${TRAIN_DURATION:-300}"

header() { printf '\n\033[1;36m=== %s ===\033[0m\n' "$1"; }
info()   { printf '\033[0;33m>>> %s\033[0m\n' "$1"; }

# Render a job from the template: job <team a|b> <index>
job() {
    local team=$1 idx=$2 ns
    if [[ $team == a ]]; then ns=first-ai-project; else ns=second-ai-project; fi
    sed -e "s/team-a-1/team-$team-$idx/g" \
        -e "s/team-a-local-queue/team-$team-local-queue/" \
        -e "s/namespace: first-ai-project/namespace: $ns/" \
        -e "s/team: a/team: $team/" \
        -e "s/job-index: \"1\"/job-index: \"$idx\"/" \
        -e "s/value: \"120\"/value: \"$TRAIN_DURATION\"/" \
        "$DIR/team-a-job-1.yaml"
}

status() {
    printf '\n'
    info "ClusterQueues (GPU):"
    oc get clusterqueues -o custom-columns=\
'NAME:.metadata.name,GPU_USED:.status.flavorsUsage[1].resources[0].total,GPU_BORROWED:.status.flavorsUsage[1].resources[0].borrowed,ADMITTED:.status.admittedWorkloads,PENDING:.status.pendingWorkloads'
    printf '\n'
    info "Jobs:"
    oc get jobs -A -l demo=kueue-preemption \
        -o custom-columns='NAMESPACE:.metadata.namespace,NAME:.metadata.name,SUSPENDED:.spec.suspend,ACTIVE:.status.active,SUCCEEDED:.status.succeeded'
    printf '\n'
    info "Workloads (why pending):"
    oc get workloads -A \
        -o custom-columns='JOB:.metadata.ownerReferences[0].name,ADMITTED:.status.conditions[?(@.type=="Admitted")].status,REASON:.status.conditions[?(@.type=="QuotaReserved")].message' \
        | grep -E 'JOB|gpu-training' || true
}

wait_running() {
    local ns=$1 want=$2 n
    for _ in $(seq 1 60); do
        n=$(oc get pods -n "$ns" -l demo=kueue-preemption --field-selector=status.phase=Running --no-headers 2>/dev/null | wc -l)
        [[ $n -ge $want ]] && return 0
        sleep 10
    done
    info "Timed out waiting for $want running pods in $ns (have $n)"
}

# ------------------------------------------------------------------
header "Cleaning up previous demo jobs"
oc delete jobs -n first-ai-project -l demo=kueue-preemption --ignore-not-found
oc delete jobs -n second-ai-project -l demo=kueue-preemption --ignore-not-found
sleep 5

header "Step 1: team-b submits 3 GPU jobs (guaranteed 1, borrows 2 idle from team-a)"
for i in 1 2 3; do job b "$i" | oc apply -f -; done
info "Waiting for all 3 team-b pods to run (first image pull can take minutes)..."
wait_running second-ai-project 3
status

header "Step 2: team-a submits 3 GPU jobs (guaranteed 2)"
info "Kueue should reclaim team-a's 2 GPUs by suspending team-b's borrowed jobs"
for i in 1 2 3; do job a "$i" | oc apply -f -; done
sleep 30
status

info "Preemption events:"
oc get events -n second-ai-project --field-selector reason=Preempted \
    -o custom-columns='JOB:.involvedObject.name,MESSAGE:.message' 2>/dev/null || true

header "Step 3: Watching re-admission until all 6 jobs complete"
for i in $(seq 1 60); do
    done_count=$(oc get jobs -A -l demo=kueue-preemption -o jsonpath='{range .items[*]}{.status.succeeded}{"\n"}{end}' | grep -c '^1$' || true)
    info "Poll $i — completed $done_count/6"
    [[ $done_count -ge 6 ]] && break
    sleep 30
done

header "Final state"
status

header "Demo complete"
echo "
What happened:
  1. team-b ran on all 3 GPUs: 1 guaranteed + 2 borrowed      (borrowingLimit)
  2. team-a asked for 3 GPUs: Kueue reclaimed its 2 guaranteed (reclaimWithinCohort)
     -> team-b's 2 borrowed jobs were SUSPENDED (not deleted)
  3. team-a's 3rd job stayed pending: the only free GPU would be
     team-b's guaranteed one, which same-priority work cannot take
  4. As GPUs freed up, Kueue re-admitted suspended/pending jobs and
     the Job controller recreated their pods
"
