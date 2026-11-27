#!/usr/bin/env bash
# prepare / audit / bench / summary / verify; paths are relative to the repository root.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${PYTHON:=python3}"
action=${1:?expected prepare, audit, bench, summary, or verify}
shift
if [[ $action == verify ]]; then
    if [[ $# == 2 && -n ${OUTPUT:-} ]]; then set -- "$@" "$OUTPUT"; fi
    exec "$PYTHON" -m experiments.rust_distributed_check "$@"
fi
if [[ -n ${OUTPUT:-} && $action != audit ]]; then
    # Place aws_run.sh job results at its collection path. Explicit --out wins.
    case $action in
        bench|prepare) set -- --out "$OUTPUT" "$@" ;;
        summary) mkdir -p "$OUTPUT"; set -- --out "$OUTPUT/summary.csv" "$@" ;;
    esac
fi
if [[ $action != summary && $action != audit && ! -x rust/flow_index/target/release/flow_distributed ]]; then
    echo 'Build flow_distributed --locked --release first' >&2
    exit 2
fi
exec "$PYTHON" -m experiments.rust_distributed_bench "$action" "$@"
