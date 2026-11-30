#!/usr/bin/env bash
# B1d on a static Spark standalone cluster, primary node of a scheduler gang job (nodes = 1 + workers).
# Starts a Spark master here with the bundled spark-class (as scripts/aws_spark_node.sh does), waits until EXPECTED_WORKERS workers registered
# (members run spark_gang_member.sh with this host's address), exports SPARK_MASTER_URL and runs the given command
# (the cell: python -m pipeline.bench matrix FILE --only CELL --results DIR), then stops the master.
#   scripts/spark_gang_primary.sh EXPECTED_WORKERS -- COMMAND...
# Environment: PYTHON (default python3), SPARK_MASTER_HOST (default: first address of `hostname -I`, else 127.0.0.1),
# SPARK_MASTER_PORT (7077), SPARK_MASTER_WEBUI_PORT (8080), WAIT_SECONDS (300).
set -euo pipefail
expected=$1; shift; [ "${1:-}" = "--" ] && shift
python=${PYTHON:-python3}
spark_home=$("$python" -c 'import os, pyspark; print(os.path.dirname(pyspark.__file__))')
host=${SPARK_MASTER_HOST:-$(hostname -I 2>/dev/null | awk '{print $1}')}
host=${host:-127.0.0.1}
port=${SPARK_MASTER_PORT:-7077}; ui=${SPARK_MASTER_WEBUI_PORT:-8080}
export SPARK_HOME=$spark_home SPARK_MASTER_HOST=$host SPARK_LOG_DIR=${SPARK_LOG_DIR:-$PWD/results/spark-logs}
export PYSPARK_PYTHON=$("$python" -c 'import sys; print(sys.executable)')
mkdir -p "$SPARK_LOG_DIR"
"$spark_home/bin/spark-class" org.apache.spark.deploy.master.Master --host "$host" --port "$port" \
    --webui-port "$ui" > "$SPARK_LOG_DIR/master.log" 2>&1 &
master=$!
trap 'kill $master 2>/dev/null || true; wait $master 2>/dev/null || true' EXIT
deadline=$(( $(date +%s) + ${WAIT_SECONDS:-300} ))
alive=0
while [ "$(date +%s)" -lt "$deadline" ]; do
    alive=$("$python" - "$host" "$ui" <<'PY' 2>/dev/null || echo 0
import json, sys, urllib.request
with urllib.request.urlopen(f"http://{sys.argv[1]}:{sys.argv[2]}/json/", timeout=5) as f:
    print(sum(w["state"] == "ALIVE" for w in json.load(f)["workers"]))
PY
)
    [ "$alive" -ge "$expected" ] && break
    sleep 2
done
[ "$alive" -ge "$expected" ] || { echo "only $alive of $expected Spark workers registered" >&2; exit 1; }
export SPARK_MASTER_URL="spark://$host:$port"
echo "Spark master $SPARK_MASTER_URL with $alive workers"
"$@"
