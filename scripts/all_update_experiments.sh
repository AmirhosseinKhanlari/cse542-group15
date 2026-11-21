#!/usr/bin/env bash
# Every update experiment, in one dated folder: step 1 (placeholder and generous labels), step 2, and both
# checkpoint checks. Ordered so later experiments reuse earlier fits from the cache.
# Usage: scripts/all_update_experiments.sh [options for every experiment]   e.g. --cache off
# Time: about 30 min with an empty cache; a few minutes when everything is cached.
set -euo pipefail
cd "$(dirname "$0")/.."

root=${OUTPUT:-results/update_experiments_$(date +%Y%m%d_%H%M%S)}
extra=("$@")

run() {
    local name=$1
    shift
    echo "=== $name"
    local started=$SECONDS
    python3 -m "$@" --output "$root/$name" ${extra[@]+"${extra[@]}"}
    echo "=== $name finished in $((SECONDS - started)) s"
}

run step1_placeholder experiments.update_comparison --config configs/update_comparison.yaml
run checkpoint_placeholder experiments.update_checkpoint_check --config configs/update_comparison.yaml
run step2 experiments.alarm_policy_comparison
run step1_generous experiments.update_comparison --config configs/update_comparison_generous_labels.yaml
run checkpoint_generous experiments.update_checkpoint_check --config configs/update_comparison_generous_labels.yaml
echo "All results in $root"
