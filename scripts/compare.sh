#!/usr/bin/env bash
# Do two runs have the same results? Compares per-batch outputs, summaries and saved arrays, ignoring
# timings, cache use and provenance. Exits with status 1 if a result differs.
# Usage: scripts/compare.sh results/<run A> results/<run B>
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -ne 2 ]; then
    echo "usage: $0 RUN_A RUN_B" >&2
    exit 2
fi
python3 -m pipeline.snapshots compare "$1" "$2"
