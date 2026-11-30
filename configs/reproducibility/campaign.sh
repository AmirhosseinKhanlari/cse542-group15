#!/usr/bin/env bash
# Driver of one independent reproduction campaign (docs/plans/reproducibility-protocol.md). Idempotent; never relaunches.
#
#   configs/reproducibility/campaign.sh RUN launch        # systems, retraining, P1, retrieval (26 vCPU) from the launch tag
#   configs/reproducibility/campaign.sh RUN launch-spark  # P2 Spark (10 vCPU) once the quota allows
#   configs/reproducibility/campaign.sh RUN status
#   configs/reproducibility/campaign.sh RUN collect       # terminal deployments: collect --full, hash-verified collection, cleanup, SG
#   configs/reproducibility/campaign.sh RUN analyze       # all terminal: tables, CAL d1, PSI+kNN, audit, costs
# RUN is run-002 or run-003. Run ids are recorded in results/reproducibility/RUN/runs.txt (Git-ignored; also in the
# progress log). Launches check out the tag $LAUNCH_TAG (both runs pin one commit) in a detached worktree.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
RUN=${1:?run-002|run-003}; CMD=${2:?command}
[[ $RUN =~ ^run-00[23]$ ]] || { echo "unknown run $RUN" >&2; exit 2; }
: "${AWS_PROFILE:=cse542}" "${AWS_REGION:=us-east-2}"; export AWS_PROFILE AWS_REGION
LAUNCH_TAG=${LAUNCH_TAG:-repro-launch-v2}
PY=${PY:-$PWD/.venv/bin/python}
LABEL=run${RUN#run-}                                   # run002 / run003
OUT=results/reproducibility/$RUN
PREFIX=s3://cse542-g15/results/reproducibility/$RUN
STATE=$OUT/runs.txt
mkdir -p "$OUT"; touch "$STATE"
WT=${WT:-$HOME/projects/cse542/cse542-repro-launch}    # detached worktree at the launch tag
BUDGET=${BUDGET:-35}; SPENT=${SPENT:?set SPENT=<cumulative estimated USD before this launch>}

run_id() { awk -v r="$1" '$1==r {print $2}' "$STATE"; }
# scheduler.aws keeps its ledger (launch.json with the expiry schedule names) next to the code it runs from: always
# run it from the launch worktree, or cleanup cannot find the schedules (bug fixed 2026-11-30 15:15).
A() { (cd "$WT" && "$PY" -m scheduler.aws --config "results/aws-runner/$1/approved.yaml" --run-id "$1" --python "$PY" "${@:2}"); }
worktree() {
    [[ -d $WT ]] || git worktree add --detach "$WT" "$LAUNCH_TAG" >/dev/null
    git -C "$WT" checkout -q --detach "$LAUNCH_TAG"
    [[ -z $(git -C "$WT" status --porcelain) ]] || { echo "launch worktree is dirty" >&2; exit 3; }
}   # the launcher runs the worktree's code with the absolute interpreter $PY (no venv inside the worktree)
ceiling() { "$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['run']['max_cost_usd'])" "$1"; }
budget_gate() {   # cumulative spend + worst-case ceilings of what is launched now must stay within the authorization
    local add=0 c
    for cfg in "$@"; do c=$(ceiling "configs/reproducibility/$RUN/aws/$cfg.yaml"); add=$("$PY" -c "print($add+$c)"); done
    "$PY" -c "import sys; s=$SPENT+$add; print(f'budget gate: spent {$SPENT:.2f} + worst case {$add:.2f} = {s:.2f} of {$BUDGET}'); sys.exit(0 if s<=$BUDGET else 4)"
}
live_vcpu() { aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,stopping,shutting-down \
              --query 'length(Reservations[].Instances[])' --output text | awk '{print 2*$1}'; }
launch() {   # role
    local role=$1 id; id=$(run_id "$role")
    if [[ -n $id ]]; then echo "$role already launched as $id (never relaunch)"; return 0; fi
    id=$LABEL-$role-$(date -u +%Y%m%d%H%M)
    if (cd "$WT" && PY=$PY configs/final-experiments/tools/launch_final.sh "configs/reproducibility/$RUN/aws/$role.yaml" "$id" \
            $([[ $role == spark ]] && echo --gang)); then
        echo "$role $id $(date -u +%FT%TZ) $(git -C "$WT" rev-parse HEAD)" >> "$STATE"   # recorded only once launched
    else
        echo "$role $id $(date -u +%FT%TZ) launch FAILED (see $WT/results/aws-runner/$id)" | tee -a "$OUT/launch-failures.txt" >&2
        return 1
    fi
}
case $CMD in
launch)
    worktree; budget_gate systems retraining p1 retrieval
    for role in systems retraining p1 retrieval; do launch $role; done ;;
launch-spark)
    worktree; used=$(live_vcpu); echo "vCPU in use: $used of 32"
    (( used + 10 <= 32 )) || { echo "quota: wait (need 10 vCPU)"; exit 5; }
    budget_gate spark; launch spark ;;
status)
    while read -r role id _; do
        A "$id" status 2>/dev/null | "$PY" -c "import json,sys; d=json.load(sys.stdin); print('$role $id', d['job_counts'], 'terminal:', (d['terminal'] or {}).get('status'), 'live:', sum(1 for i in d.get('instances',[]) if i.get('state')=='running'))" || echo "$role $id: status unavailable"
    done < "$STATE" ;;
collect)
    while read -r role id _; do
        t=$(A "$id" status 2>/dev/null | "$PY" -c "import json,sys; d=json.load(sys.stdin); live=[i for i in d.get('instances',[]) if i.get('state') in ('pending','running','stopping','shutting-down')]; print('yes' if d['terminal'] and not live else 'no')")
        [[ $t == yes ]] || { echo "$id: still running"; continue; }
        A "$id" collect --full > "$OUT/collect-$id.log" 2>&1 || echo "$id: collect --full reported problems"
        "$PY" -m experiments.final_collect "$id" --prefix "$PREFIX" --out "$OUT/collected"
        A "$id" cleanup --expiry-teardown | "$PY" -c "import json,sys; d=json.load(sys.stdin); print('$id cleanup: terminated', d['all_terminated'], 'volumes', d['volumes'], 'schedules', sum(s['present'] for s in d['schedules']))"
        sg=$(cat "$WT/results/aws-runner/$id/security-group.txt")
        aws ec2 describe-security-groups --group-ids "$sg" >/dev/null 2>&1 && aws ec2 delete-security-group --group-id "$sg" && echo "$id: SG $sg deleted" || true
    done < "$STATE" ;;
analyze)
    "$PY" -m experiments.final_tables --collection "$OUT/collected" --workloads results/final-evaluation/workloads --out "$OUT/tables"
    for c in $(ls -d "$OUT"/collected/*-systems-*/attempts/Rk-*/*/results/Rk-* "$OUT"/collected/*-p1-*/attempts/Rk-*/*/results/Rk-* 2>/dev/null); do
        wid=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['reproducibility']['workload']['workload_id'])" "$c/run.json")
        [[ -f $OUT/cal-d1/$wid.json ]] || "$PY" -m experiments.final_cal_d1 --cell "$c" --source "$HOME/data/cesnet-tls22/raw/CESNET-TLS22-XS.h5" --out "$OUT/cal-d1"
    done
    "$PY" -m experiments.final_psi_knn --collection "$OUT/collected" --cal-d1 "$OUT/cal-d1" --workloads results/final-evaluation/workloads --out "$OUT/tables"
    "$PY" -m experiments.final_audit --collection "$OUT/collected" --out "$OUT/tables" || echo "audit flagged rows"
    # deployments that failed in bootstrap were never collected: end-time upper bounds from console logs (progress log)
    ENDED=(); [[ $RUN == run-003 ]] && ENDED=(--ended run003-spark-202611301322=2026-11-30T13:30:00Z)
    "$PY" -m experiments.final_costs --collection "$OUT/collected" --records "$WT/results/aws-runner" --runs "$LABEL-*" \
        --out "$OUT/tables" "${ENDED[@]}" ;;
*) echo "unknown command $CMD" >&2; exit 2 ;;
esac
