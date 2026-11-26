#!/usr/bin/env bash
# Check that the Rust kNN (histogram / partition) and bitmap ports reproduce the Python reference byte for byte.
# The reference code is not on this branch: it is taken read-only from commit 09d1243 (experiment/bitmap-knn)
# with `git archive`, the fixtures are exported into a new folder, then compared with `flow-index parity`
# (exit status 1 on a difference).
# Usage: scripts/rust_knn_parity.sh [WORKLOAD_ROOT [SIZES...]]   e.g. results/flow_retrieval_workload_extended_20261125 1000 4000 30000
# Needs cargo and the reference commit in this clone (git fetch origin experiment/bitmap-knn). About 2 min for the
# edge cases; add about 4 min with a workload at 1,000, 4,000 and 30,000 rows.
set -euo pipefail
cd "$(dirname "$0")/.."

out=${OUTPUT:-results/rust_knn_parity_$(date +%Y%m%d_%H%M%S)}
revision=09d1243518883cc77bd7481da8a5f5415feee4c8
tree=$(mktemp -d)
trap 'rm -rf "$tree"' EXIT
git archive "$revision" pipeline experiments | tar -x -C "$tree"
echo "$revision" > "$tree/REVISION"
args=()
if [ $# -gt 0 ]; then
    args=(--workload "$1")
    shift
    [ $# -gt 0 ] && args+=(--sizes "$@")
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -m experiments.rust_knn_parity export "$out" --reference-tree "$tree" ${args[@]+"${args[@]}"}
cargo run --release --quiet --manifest-path rust/flow_index/Cargo.toml --bin flow-index -- parity "$out"
