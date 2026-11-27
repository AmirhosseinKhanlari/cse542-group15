#!/usr/bin/env bash
# Linux private host: one foreground worker in the caller's supervisor/cgroup.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 5 ]]; then
    echo "usage: $0 STAGE SHARD_ID A|B|C|D PRIVATE_IP:PORT NEW_PORT_FILE" >&2
    exit 2
fi
stage=$1 id=$2 backend=$3 listen=$4 port_file=$5
[[ -r "$stage/manifest.txt" && -x rust/flow_index/target/release/flow_distributed ]]
"${PYTHON:-python3}" -c 'from experiments.benchmark_flow_retrieval import guard; print("available bytes:",guard())'
# Keep the accept phase bounded too. Preserve the actual worker's exit status.
exec timeout --kill-after=5s "${WORKER_TTL:-10m}" rust/flow_index/target/release/flow_distributed worker \
    --manifest "$stage/manifest.txt" --shard-root "$stage" --shard-id "$id" --backend "$backend" \
    --listen "$listen" --port-file "$port_file"
