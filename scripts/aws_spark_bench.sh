#!/usr/bin/env bash
# Run the distributed PSI benchmark on the Spark master and upload the results to S3.
# Run on the master of a cluster started by scripts/aws_spark_cluster.sh (it is the AUTORUN command),
# from the repository root. See docs/developer/aws-spark.md.
#
# Usage: scripts/aws_spark_bench.sh [--workers 1,2,4] [--scales 1,10] [--variants S,D1,D2,D3,D4]
#                                   [--repeats 3] [--window 1000] [--local] [--tag NAME]
#                                   [--psi-on driver|reducers] [--max-d2-rows N]
#   Lists are comma-separated (no spaces), so the command fits in aws_spark_cluster.sh --autorun.
#   --workers   worker counts to use, one Spark application each (each must be <= the cluster's workers)
#   --scales    ×K copies of the flows; prepared under s3://$BUCKET/data/psi/x<K> if missing
#   --local     also run each scale in Spark local mode on the master alone (single-node reference)
#   --psi-on    reducers: PSI is computed where each (window, feature) is reduced and only exact digests
#               reach the driver (S and D4 only; needed from about x50 on). Default driver.
#   The sequential result is computed once per scale (truth_x<K>.json) and reused by later applications.
# Environment: BUCKET (cse542-g15), INPUTS (inputs/v3), DATA (s3://$BUCKET/data/psi),
#   REFERENCE (the frozen detector reference; default: from INPUTS, else s3://$BUCKET/data/psi/frozen/reference.json),
#   SPARK_MASTER_URL (set on the master), PRICE_PER_HOUR (default: looked up for the instance type),
#   EXECUTOR_MEMORY (5g; must fit the workers' WORKER_MEMORY).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /etc/profile.d/spark.sh ] && . /etc/profile.d/spark.sh

workers=1,2,4; scales=1,10; variants=S,D1,D2,D3,D4; repeats=3; window=1000; local=0; tag=bench; psi_on=driver; max_d2=0
while [ $# -gt 0 ]; do
    case "$1" in
        --workers) workers=$2; shift 2 ;;
        --scales) scales=$2; shift 2 ;;
        --variants) variants=$2; shift 2 ;;
        --repeats) repeats=$2; shift 2 ;;
        --window) window=$2; shift 2 ;;
        --local) local=1; shift ;;
        --tag) tag=$2; shift 2 ;;
        --psi-on) psi_on=$2; shift 2 ;;
        --max-d2-rows) max_d2=$2; shift 2 ;;
        *) sed -n '2,20p' "$0"; exit 2 ;;
    esac
done
: "${BUCKET:?set BUCKET}"
: "${SPARK_MASTER_URL:?run on the master of a cluster from scripts/aws_spark_cluster.sh}"
inputs=${INPUTS:-inputs/v3}
data=${DATA:-s3://$BUCKET/data/psi}
python=${PYTHON:-/opt/venv/bin/python}
workers=${workers//,/ }; scales=${scales//,/ }; variants=${variants//,/ }
max_workers=$(printf '%s\n' $workers | sort -n | tail -1)

token=$(curl -sf -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' || true)
itype=$(curl -sf -m 2 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-type || true)
case "$itype" in
    m7i-flex.large) default_price=0.0958 ;;
    c6i.xlarge) default_price=0.17 ;;
    c6i.2xlarge) default_price=0.34 ;;
    *) default_price=0 ;;
esac
price=${PRICE_PER_HOUR:-$default_price}

name=${tag}_${SPARK_CLUSTER:-cluster}_$(date -u +%Y%m%d_%H%M%S)
root=results/spark/$name
dest=s3://$BUCKET/results/spark/$name
mkdir -p "$root"
exec > >(tee -a "$root/run.log") 2>&1
finish() {
    local status=$?
    set +e
    echo "=== Exit status $status"
    # Whole-cluster bill so far: every node (master + workers) since the master booted, idle time included.
    $python - "$root/cluster.json" "${cluster_workers:-0}" "$price" "$itype" "${SPARK_CLUSTER:-}" "$status" <<'PY'
import json, sys
path, workers, price, itype, cluster, status = sys.argv[1:]
up_h = float(open("/proc/uptime").read().split()[0]) / 3600
nodes = int(workers) + 1
ebs = nodes * 30 * 0.08 / 730 * up_h          # 30 GiB gp3 per node at $0.08 per GiB-month
json.dump({"cluster": cluster, "instance_type": itype, "price_per_hour": float(price), "nodes": nodes,
           "master_uptime_h": round(up_h, 3), "ec2_usd": round(nodes * float(price) * up_h, 4),
           "ebs_usd": round(ebs, 4), "exit_status": int(status)}, open(path, "w"), indent=1)
PY
    $python spark/psi_summary.py "$root/results.jsonl" "$root/cluster.json" > "$root/summary.md" 2>/dev/null && cat "$root/summary.md"
    aws s3 sync "$root" "$dest" --only-show-errors && echo "Results: $dest"
}
trap finish EXIT
echo "Cluster ${SPARK_CLUSTER:-?} master $SPARK_MASTER_URL ($itype at \$$price/h); commit $(git rev-parse --short HEAD)"
echo "workers: $workers; scales: $scales; variants: $variants; repeats: $repeats; window: $window; PSI on: $psi_on"

# Wait (up to 15 minutes) until the cluster has enough workers registered.
ui=http://${SPARK_MASTER_URL#spark://}; ui=${ui%:7077}:8080/json/
alive() { curl -sf -m 5 "$ui" | $python -c "import json,sys; print(sum(w['state']=='ALIVE' for w in json.load(sys.stdin)['workers']))" 2>/dev/null || echo 0; }
for _ in $(seq 90); do [ "$(alive)" -ge "$max_workers" ] && break; sleep 10; done
cluster_workers=$(alive)
echo "Workers alive: $cluster_workers (need $max_workers)"
[ "$cluster_workers" -ge "$max_workers" ] || { echo "not enough workers registered"; exit 1; }

# Inputs: the frozen dataset from S3, then the partitioned benchmark copies (once per scale).
missing=
for k in $scales; do
    aws s3 ls "$data/x$k/part-00000.parquet" >/dev/null 2>&1 || missing="$missing $k"
done
if [ -n "$missing" ]; then
    echo "=== Preparing scales:$missing"
    aws s3 cp "s3://$BUCKET/$inputs/data-cleaning/output/flows_sorted.parquet" data-cleaning/output/flows_sorted.parquet --only-show-errors
    ref_path=results/mixed_replay_20261120_v3_clean/reference.json
    for uri in ${REFERENCE:-} "s3://$BUCKET/$inputs/$ref_path" "s3://$BUCKET/data/psi/frozen/reference.json"; do
        aws s3 cp "$uri" "$ref_path" --only-show-errors 2>/dev/null && { echo "Reference: $uri"; break; }
    done
    [ -f "$ref_path" ] || { echo "frozen detector reference not found: upload it (see docs/developer/aws-spark.md)"; exit 1; }
    $python spark/prepare_psi_data.py --dest "$data" --scales $missing --reference "$ref_path"
fi
aws s3 cp "$data/manifest.json" "$root/data_manifest.json" --only-show-errors || true

run() {   # run LABEL -- spark-submit args
    local label=$1; shift
    echo "=== $label"
    spark-submit --conf spark.driver.memory=3g --conf spark.driver.maxResultSize=2g "$@" spark/psi_bench.py \
        --data "$data" --window "$window" --psi-on "$psi_on" --max-d2-rows "$max_d2" \
        --variants $variants --repeats "$repeats" --price-per-hour "$price" --executor-memory "${EXECUTOR_MEMORY:-5g}" --label "$label" \
        --out "$root/results.jsonl" "${BENCH_ARGS[@]}"
}

for k in $scales; do
    for n in $workers; do
        BENCH_ARGS=(--scale "$k" --workers "$n" --truth "$root/truth_x$k.json")
        run "x$k-w$n" --master "$SPARK_MASTER_URL"
    done
    if [ "$local" = 1 ]; then
        BENCH_ARGS=(--scale "$k" --nodes 1 --truth "$root/truth_x$k.json")
        run "x$k-local" --master "local[2]"
    fi
done
