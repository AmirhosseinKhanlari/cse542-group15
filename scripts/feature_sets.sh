#!/usr/bin/env bash
# Feature-set comparison: nine published flow features against the saved 57-feature forest, both tuned to a
# 10% validation false-positive budget, scored on the existing Step 1 replay plan (exploratory).
# Usage: scripts/feature_sets.sh [options]          e.g. OUTPUT=results/my_name scripts/feature_sets.sh
# Needs the local data, results/app_disjoint.joblib and the Step 1 run results/update_comparison_20261120_final/.
# Time: a few minutes (two 100-tree fits on the training group with the refit check).
set -euo pipefail
cd "$(dirname "$0")/.."

out=${OUTPUT:-results/feature_set_comparison_$(date +%Y%m%d_%H%M%S)}
python3 -m experiments.feature_set_comparison --config configs/feature_set_comparison.yaml --output "$out" "$@"
echo "Results in $out"
