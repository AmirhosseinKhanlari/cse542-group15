#!/usr/bin/env bash
# Check that the Rust port (rust/flow_index) reproduces the Python indexes byte for byte: export the
# Python fixtures to a new folder, then compare them with `flow-index parity` (exit status 1 on a difference).
# Usage: scripts/rust_parity.sh [WORKLOAD_ROOT [SIZES...]]   e.g. results/flow_retrieval_workload_extended_20261125 1000 30000
# Needs cargo. About 4 min for the edge cases; add about 4 min with a workload at 1,000 and 30,000 rows.
set -euo pipefail
cd "$(dirname "$0")/.."

out=${OUTPUT:-results/rust_parity_$(date +%Y%m%d_%H%M%S)}
args=()
if [ $# -gt 0 ]; then
    args=(--workload "$1")
    shift
    [ $# -gt 0 ] && args+=(--sizes "$@")
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -m experiments.rust_parity export "$out" ${args[@]+"${args[@]}"}
cargo run --release --quiet --manifest-path rust/flow_index/Cargo.toml -- parity "$out"
