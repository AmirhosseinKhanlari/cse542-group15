#!/usr/bin/env bash
# Update-strategy comparison, step 1: keep / incremental / full retrain / threshold only, scheduled updates.
# Usage: scripts/step1.sh [placeholder|generous] [options]     e.g. scripts/step1.sh generous --cache off
#   placeholder: 50 labels per batch, 10-batch delay, update every 20 batches (configs/update_comparison.yaml)
#   generous:    200 labels, 2-batch delay, every 5 batches (configs/update_comparison_generous_labels.yaml)
# Time with an empty cache: about 3 min (placeholder) or 11 min (generous); a rerun takes seconds.
set -euo pipefail
cd "$(dirname "$0")/.."

labels=${1:-placeholder}
if [ $# -gt 0 ]; then shift; fi
case "$labels" in
    placeholder) config=configs/update_comparison.yaml ;;
    generous)    config=configs/update_comparison_generous_labels.yaml ;;
    *) echo "usage: $0 [placeholder|generous] [options]" >&2; exit 2 ;;
esac

out=${OUTPUT:-results/update_comparison_${labels}_$(date +%Y%m%d_%H%M%S)}
python3 -m experiments.update_comparison --config "$config" --output "$out" "$@"
echo "Results in $out"
