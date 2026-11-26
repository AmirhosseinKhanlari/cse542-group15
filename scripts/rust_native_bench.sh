#!/usr/bin/env bash
# Native benchmark of retrieval scores (bounded brute, bounded CSR/color, bitmap) and packed kNN (histogram vs
# partition, direct and simulated shards) on a certified workload: stage the inputs and oracles, then run every
# trial in a fresh, verified worker process (guide: docs/developer/rust-knn-bitmap.md).
# Usage: scripts/rust_native_bench.sh WORKLOAD_ROOT [native_bench options]
#   e.g. scripts/rust_native_bench.sh results/flow_retrieval_workload_extended_20261125 --repeats 3 --affinity 0x4
# Set RUSTFLAGS="-C target-cpu=native" for the optional host-specific build. Needs cargo. About 10 min.
set -euo pipefail
cd "$(dirname "$0")/.."

root=${1:?usage: scripts/rust_native_bench.sh WORKLOAD_ROOT [options]}
shift
out=${OUTPUT:-results/rust_native_bench_$(date +%Y%m%d_%H%M%S)}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
python3 -m experiments.rust_native_stage "$root" "$out/stage"
cargo build --release --quiet --manifest-path rust/flow_index/Cargo.toml --bin native_bench
rust/flow_index/target/release/native_bench run "$out/stage" "$out/run" "$@"
