#!/usr/bin/env bash
# B1d gang member: one Spark worker attached to the primary's master until the scheduler releases this node.
#   scripts/spark_gang_member.sh PRIMARY_HOST [CORES] [MEMORY]
# Needs the scheduler to substitute the primary's address (the {primary_host} placeholder; scheduler handoff).
set -euo pipefail
primary=$1; cores=${2:-2}; memory=${3:-3g}
python=${PYTHON:-python3}
spark_home=$("$python" -c 'import os, pyspark; print(os.path.dirname(pyspark.__file__))')
export SPARK_HOME=$spark_home SPARK_LOG_DIR=${SPARK_LOG_DIR:-$PWD/results/spark-logs}
export PYSPARK_PYTHON=$("$python" -c 'import sys; print(sys.executable)')
mkdir -p "$SPARK_LOG_DIR"
# Foreground worker (the scheduler stops the member command when the primary finishes), as scripts/aws_spark_node.sh.
exec "$spark_home/bin/spark-class" org.apache.spark.deploy.worker.Worker "spark://$primary:${SPARK_MASTER_PORT:-7077}" \
    --cores "$cores" --memory "$memory"
