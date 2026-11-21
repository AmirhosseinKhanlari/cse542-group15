#!/usr/bin/env bash
# Update-policy comparison, step 2: scheduled versus alarm-triggered updates for every strategy, with the
# drift detector checking each batch (configs/alarm_policy.yaml, placeholder labels).
# Usage: scripts/step2.sh [options]     e.g. scripts/step2.sh --cache off
# Time: about 7.5 min the first time (after step1.sh placeholder); about 1 min for a rerun.
set -euo pipefail
cd "$(dirname "$0")/.."

out=${OUTPUT:-results/alarm_policy_$(date +%Y%m%d_%H%M%S)}
python3 -m experiments.alarm_policy_comparison --output "$out" "$@"
echo "Results in $out"
