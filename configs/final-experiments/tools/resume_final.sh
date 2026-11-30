#!/usr/bin/env bash
# Resume the final evaluation after a disconnect (docs/plans/final-evaluation-handoff.md §6b). NEVER launches anything.
#
#   configs/final-experiments/tools/resume_final.sh status     # state of every final run (read-only)
#   configs/final-experiments/tools/resume_final.sh collect    # terminal runs: collect, verify, clean up, delete SG
#   configs/final-experiments/tools/resume_final.sh analyze    # all terminal: tables, PSI+kNN, audit (local only)
#   configs/final-experiments/tools/resume_final.sh publish vN REASON   # create-only upload of a NEW version (v1, v2 exist)
#
# Idempotent: collection is incremental and hash-verified, cleanup re-checks, the publisher never overwrites.
# A run that is still live is skipped by collect (never cancelled or terminated here).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
: "${AWS_PROFILE:=cse542}" "${AWS_REGION:=us-east-2}"; export AWS_PROFILE AWS_REGION
PY=${PY:-$HOME/data/pipeline-runner/venv-mac/bin/python}             # scheduler CLI (runner venv)
APY=${APY:-.venv/bin/python}                      # analysis: uv sync --frozen --group aws --group faiss --group analysis
ACTIVE="final-retrieval-202611300321 final-p1-202611300251 final-spark-202611300500"
DONE="final-systems-p0-202611300248 final-retraining-202611300250"     # collected and cleaned up
SUPERSEDED="final-retrieval-202611300247 final-spark-202611300428"     # outcome records only (cleaned up)
ALL="$ACTIVE $DONE $SUPERSEDED"
A() { $PY -m scheduler.aws --config "results/aws-runner/$1/approved.yaml" --run-id "$1" --python "$PY" "${@:2}"; }
terminal() {   # prints yes when the run has a terminal manifest and no live instance
  A "$1" status 2>/dev/null | $PY -c "import json,sys; d=json.load(sys.stdin); live=[i for i in d.get('instances',[]) if i.get('state') in ('pending','running','stopping','shutting-down')]; print('yes' if d['terminal'] and not live else 'no')"
}
case "${1:-status}" in
status)
  for id in $ACTIVE; do
    A "$id" status 2>/dev/null | $PY -c "import json,sys; d=json.load(sys.stdin); print('$id', d['job_counts'], 'terminal:', (d['terminal'] or {}).get('status'), 'live instances:', sum(1 for i in d.get('instances',[]) if i.get('state')=='running'))"
  done
  echo "live instances in the account: $(aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,stopping,shutting-down --query 'length(Reservations[].Instances[])')"
  echo "expiry schedules: $(aws scheduler list-schedules --query 'length(Schedules)')";;
collect)
  for id in $ACTIVE; do
    if [ "$(terminal "$id")" != yes ]; then echo "$id: still running, skipped"; continue; fi
    A "$id" collect --full > "results/aws-runner/$id/collect.log" 2>&1 || { echo "$id: collect reported problems (see collect.log)"; }
    $APY -m experiments.final_collect "$id" --out results/final-evaluation/collected
    A "$id" cleanup --expiry-teardown | $PY -c "import json,sys; d=json.load(sys.stdin); print('$id cleanup: terminated', d['all_terminated'], 'volumes', d['volumes'], 'schedules left', sum(s['present'] for s in d['schedules']))"
    sg=$(cat "results/aws-runner/$id/security-group.txt")
    if aws ec2 describe-security-groups --group-ids "$sg" >/dev/null 2>&1; then
      aws ec2 delete-security-group --group-id "$sg" && echo "$id: SG $sg deleted"
    else echo "$id: SG $sg already gone"; fi
    aws lambda get-function --function-name "$id-expiry" >/dev/null 2>&1 && echo "$id: WARNING expiry Lambda still present" || true
  done;;
analyze)
  for id in $ACTIVE; do [ -f "results/final-evaluation/collected/$id/collection.json" ] || { echo "$id not collected yet"; exit 2; }; done
  cells=$(ls -d results/final-evaluation/collected/final-p1-202611300251/attempts/Rk-*/*/results/Rk-* \
               results/final-evaluation/collected/final-systems-p0-202611300248/attempts/Rk-*/*/results/Rk-* 2>/dev/null)
  for c in $cells; do                                # CAL d1 for every Rk workload not yet reconstructed (validated)
    wid=$($APY -c "import json,sys; print(json.load(open(sys.argv[1]))['reproducibility']['workload']['workload_id'])" "$c/run.json")
    [ -f "results/final-evaluation/cal-d1/$wid.json" ] || $APY -m experiments.final_cal_d1 --cell "$c" \
        --source "$HOME/data/cesnet-tls22/raw/CESNET-TLS22-XS.h5"
  done
  $APY -m experiments.final_tables --out results/final-evaluation/tables
  $APY -m experiments.final_psi_knn --out results/final-evaluation/tables
  $APY -m experiments.final_audit --out results/final-evaluation/tables || echo "audit flagged rows: see results/final-evaluation/tables/manifests/matrix_audit.md";;
publish)
  $APY -c "import json,sys; s=json.load(open('results/final-evaluation/tables/STATUS.json')); sys.exit(0 if s['complete'] else 3)" \
    || { echo "tables are INCOMPLETE: run collect + analyze after every run is terminal"; exit 3; }
  v=${2:?usage: $0 publish vN   (v1 and v2 are published and immutable; a rebuilt table set needs a new version)}
  $APY -m experiments.final_publish --prefix "s3://cse542-g15/results/final-evaluation/$v/" --supersedes "${3:?reason}";;
*) echo "usage: $0 status|collect|analyze|publish" >&2; exit 2;;
esac
