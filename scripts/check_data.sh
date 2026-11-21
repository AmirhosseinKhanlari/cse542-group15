#!/usr/bin/env bash
# Check the v3 app groups (one group per app, final test reserved) and that the local dataset is
# the exact file they were built from (seconds).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m pipeline.app_groups check --groups splits/app_groups_v3.json \
    --data data-cleaning/output/flows_sorted.parquet
