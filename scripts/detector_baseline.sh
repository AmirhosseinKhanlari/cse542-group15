#!/usr/bin/env bash
# The frozen v3 drift-detector baseline: mixed-batch replay checks with configs/drift_experiment.yaml
# (false-alarm check, Selfmite and benign-shift checks; about 1 minute).
# Extra options go to the experiment, e.g.: scripts/detector_baseline.sh --config my_settings.yaml
set -euo pipefail
cd "$(dirname "$0")/.."

out=${OUTPUT:-results/mixed_replay_$(date +%Y%m%d_%H%M%S)}
python3 -m experiments.mixed_replay_check --output "$out" "$@"
echo "Results in $out"
