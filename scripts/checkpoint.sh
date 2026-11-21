#!/usr/bin/env bash
# Checkpoint check: did continuing to update help? Compares each updating strategy with its own model as it
# was just before the first update that could use the Selfmite (or benign-shift) labels.
# Usage: scripts/checkpoint.sh [placeholder|generous] [options]
# Time: 1-2 min after step1.sh with the same labels (it reuses step 1's fits); much longer with an empty cache.
set -euo pipefail
cd "$(dirname "$0")/.."

labels=${1:-placeholder}
if [ $# -gt 0 ]; then shift; fi
case "$labels" in
    placeholder) config=configs/update_comparison.yaml ;;
    generous)    config=configs/update_comparison_generous_labels.yaml ;;
    *) echo "usage: $0 [placeholder|generous] [options]" >&2; exit 2 ;;
esac

out=${OUTPUT:-results/update_checkpoint_${labels}_$(date +%Y%m%d_%H%M%S)}
python3 -m experiments.update_checkpoint_check --config "$config" --output "$out" "$@"
echo "Results in $out"
