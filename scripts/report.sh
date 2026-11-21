#!/usr/bin/env bash
# Reprint the report of an earlier update-experiment run from its summary.json, without rerunning anything.
# Usage: scripts/report.sh results/<run folder>
set -euo pipefail
cd "$(dirname "$0")/.."

dir=${1:?usage: scripts/report.sh RESULTS_DIR}
kind=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["kind"])' "$dir/summary.json")
case "$kind" in
    update-strategy*) module=experiments.update_comparison ;;
    update-policy*)   module=experiments.alarm_policy_comparison ;;
    checkpoint*)      module=experiments.update_checkpoint_check ;;
    *) echo "No report command for '$kind'; see $dir/report.md" >&2; exit 2 ;;
esac
python3 -m "$module" --report-from "$dir"
