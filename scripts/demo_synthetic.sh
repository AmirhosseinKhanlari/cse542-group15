#!/usr/bin/env bash
# The synthetic end-to-end demo with mock components (seconds; no real data needed).
# Writes one CSV row per batch.
set -euo pipefail
cd "$(dirname "$0")/.."

out=${OUTPUT:-results/synthetic_demo_$(date +%Y%m%d_%H%M%S).csv}
python3 -m experiments.synthetic_demo --output "$out" "$@"
