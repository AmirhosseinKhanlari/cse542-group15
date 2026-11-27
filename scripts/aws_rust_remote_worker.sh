#!/usr/bin/env bash
# One distributed epoch on a worker host, started over SSH by scripts/aws_rust_bench.sh (not an experiment job).
# Runs the unchanged worker helper (scripts/aws_rust_distributed_worker.sh) and, beside it, scripts/proc_hwm.py,
# which records the worker's kernel memory high-water mark. Files: EPOCH.port (written by the worker when it is
# ready), EPOCH.log (worker output and exit status), EPOCH.hwm.json.
# Usage: scripts/aws_rust_remote_worker.sh STAGE SHARD_ID A|B|C|D PRIVATE_IP:PORT EPOCH_PATH_PREFIX
set -uo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 5 ]]; then
    echo "usage: $0 STAGE SHARD_ID A|B|C|D PRIVATE_IP:PORT EPOCH_PATH_PREFIX" >&2
    exit 2
fi
stage=$1 id=$2 arm=$3 listen=$4 ep=$5
export PATH=/opt/venv/bin:$PATH PYTHON=${PYTHON:-/opt/venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$(dirname "$ep")"
rm -f "$ep.port" "$ep.hwm.json" "$ep.log"
"$PYTHON" scripts/proc_hwm.py --name flow_distributed --out "$ep.hwm.json" &
poll=$!
scripts/aws_rust_distributed_worker.sh "$stage" "$id" "$arm" "$listen" "$ep.port" > "$ep.log" 2>&1
status=$?
kill "$poll" 2>/dev/null
wait "$poll"
echo "worker exit status $status" >> "$ep.log"
exit "$status"
