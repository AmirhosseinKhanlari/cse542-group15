#!/usr/bin/env bash
# E2 Stage 0 (docs/developer/retraining-stage0.md): reproduce the recorded retraining runs from an EMPTY cache,
# stop unless every per-batch result matches exactly, then compare frozen and retrained models at matched FPR.
# Usage: E1_PREREG=docs/developer/<e1-prereg>.md scripts/stage0.sh      (E1 preregistration committed first), or
#        ACCEPT_E1_EXPOSURE=1 scripts/stage0.sh                         (record that E1 was not preregistered)
# Reference runs (override with REF_PLACEHOLDER, REF_GENEROUS, REF_ALARM):
#   results/update_comparison_20261120_final, ..._final_generous, results/alarm_policy_20261120_final
# Time with an empty cache on a 24-core machine: about 25 min (step 1 ~3, step 2 ~7.5, generous ~11, analysis ~1).
set -euo pipefail
cd "$(dirname "$0")/.."

# E1 isolation (research-assessment-final.md, Section 5.7): these runs save frozen-forest scores of replay flows.
accept=()
if [ -n "${E1_PREREG:-}" ]; then
    git ls-files --error-unmatch "$E1_PREREG" >/dev/null 2>&1 || { echo "E1_PREREG $E1_PREREG is not tracked by Git" >&2; exit 2; }
    git diff --quiet HEAD -- "$E1_PREREG" || { echo "E1_PREREG $E1_PREREG has uncommitted changes" >&2; exit 2; }
elif [ "${ACCEPT_E1_EXPOSURE:-0}" = "1" ]; then
    accept=(--accept-e1-exposure)
else
    echo "Set E1_PREREG=<committed E1 preregistration> or ACCEPT_E1_EXPOSURE=1 (see Section 5.7)" >&2
    exit 2
fi

ref_placeholder=${REF_PLACEHOLDER:-results/update_comparison_20261120_final}
ref_generous=${REF_GENEROUS:-results/update_comparison_20261120_final_generous}
ref_alarm=${REF_ALARM:-results/alarm_policy_20261120_final}
for ref in "$ref_placeholder" "$ref_generous" "$ref_alarm"; do
    [ -d "$ref" ] || { echo "missing reference run $ref" >&2; exit 2; }
done

out=${OUTPUT:-results/stage0_$(date +%Y%m%d_%H%M%S)}
cache_dir=${out}_cache                      # new and empty: every fit and prediction is computed again
if [ -e "$out" ] || [ -e "$cache_dir" ]; then echo "$out or $cache_dir exists; choose a new OUTPUT" >&2; exit 2; fi
mkdir -p "$out"
cache=(--cache use --cache-dir "$cache_dir")

python3 -m experiments.update_comparison --config configs/update_comparison.yaml \
    --output "$out/step1_placeholder" "${cache[@]}" | tee "$out/step1_placeholder.log"
python3 -m experiments.retraining_stage0 verify "$ref_placeholder" "$out/step1_placeholder" | tee "$out/verify_step1_placeholder.txt"

python3 -m experiments.alarm_policy_comparison --output "$out/step2" "${cache[@]}" | tee "$out/step2.log"
python3 -m experiments.retraining_stage0 verify "$ref_alarm" "$out/step2" | tee "$out/verify_step2.txt"

python3 -m experiments.update_comparison --config configs/update_comparison_generous_labels.yaml \
    --output "$out/step1_generous" "${cache[@]}" | tee "$out/step1_generous.log"
python3 -m experiments.retraining_stage0 verify "$ref_generous" "$out/step1_generous" | tee "$out/verify_step1_generous.txt"

# The cache must not change results: a warm rerun of step 1 must be identical to the cold one.
python3 -m experiments.update_comparison --config configs/update_comparison.yaml \
    --output "$out/step1_placeholder_warm" "${cache[@]}" > "$out/step1_placeholder_warm.log"
python3 -m pipeline.snapshots compare "$out/step1_placeholder" "$out/step1_placeholder_warm" | tee "$out/cache_check.txt"

python3 -m experiments.retraining_stage0 analyze "${accept[@]}" --output "$out/matched_fpr" \
    --step1 "step1_placeholder=$out/step1_placeholder" --step1 "step1_generous=$out/step1_generous" \
    --step2 "step2=$out/step2"
echo "Stage 0 results in $out (cache in $cache_dir; safe to delete)"
