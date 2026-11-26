#!/usr/bin/env bash
# Distributed PSI on the fixed development workload across EC2 worker hosts (handoff section 1).
# Run on the master of a cluster from `scripts/aws_spark_cluster.sh up N --script aws_psi_dev_bench.sh`, from the
# repository root. See docs/developer/aws-spark.md#distributed-psi-on-the-development-workload.
#
# Usage: scripts/aws_psi_dev_bench.sh [--workers 1,2,4] [--replicas 1,4,8] [--repeats 3] [--in-flight 8]
#                                    [--schemes 1x1,16x8] [--latency-replicas 1] [--cold-replicas 1] [--tag NAME]
#   --schemes   partition schemes WINDOWSxSHARDS: windows per Spark job x shards per task. 1x1 = one window per
#               job, one shard per task (per-window latency); 16x8 = 16 windows per job, one window per task.
#   --latency-replicas  replica factors for the 1x1 scheme (default 1; other schemes use --replicas)
#   --cold-replicas     replica factors that also get a cold run from S3 (default 1)
# Results are synced to S3 after every step and every 5 minutes, so a run cut short keeps what it finished.
# Environment: BUCKET (cse542-g15), DEV (S3 prefix holding parallel_store_20261125/ and
#   bounded_memory_profile_20261125/events.jsonl; default s3://$BUCKET/inputs/psi-dev),
#   REFERENCE, THRESHOLDS (default: the frozen v3 files in inputs/v3, else data/psi/frozen), PRICE_PER_HOUR.
# Order: validate inputs (hashes, row identities, capture allowlist) -> direct sequential reference on this host
#   (cold from S3, then warm from local disk) -> for each worker count, one Spark application (cold run from S3,
#   then warm runs from worker-local copies). Every run is compared with the sequential result and the trace.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /etc/profile.d/spark.sh ] && . /etc/profile.d/spark.sh

workers=1,2,4; replicas=1,4,8; repeats=3; in_flight=8; schemes=1x1,16x8; latency_replicas=1; cold_replicas=1; tag=psidev
while [ $# -gt 0 ]; do
    case "$1" in
        --workers) workers=$2; shift 2 ;;
        --replicas) replicas=$2; shift 2 ;;
        --repeats) repeats=$2; shift 2 ;;
        --in-flight) in_flight=$2; shift 2 ;;
        --schemes) schemes=$2; shift 2 ;;
        --latency-replicas) latency_replicas=$2; shift 2 ;;
        --cold-replicas) cold_replicas=$2; shift 2 ;;
        --tag) tag=$2; shift 2 ;;
        *) sed -n '2,20p' "$0"; exit 2 ;;
    esac
done
: "${BUCKET:?set BUCKET}"
: "${SPARK_MASTER_URL:?run on the master of a cluster from scripts/aws_spark_cluster.sh}"
dev=${DEV:-s3://$BUCKET/inputs/psi-dev}
store=$dev/parallel_store_20261125
trace=$dev/bounded_memory_profile_20261125/events.jsonl
python=${PYTHON:-/opt/venv/bin/python}
workers=${workers//,/ }; replicas=${replicas//,/ }; schemes=${schemes//,/ }
latency_replicas=${latency_replicas//,/ }; cold_replicas=${cold_replicas//,/ }
max_workers=$(printf '%s\n' $workers | sort -n | tail -1)

pick() {   # first existing S3 object among the arguments
    for uri in "$@"; do aws s3 ls "$uri" >/dev/null 2>&1 && { echo "$uri"; return; }; done
    echo "missing: $*" >&2; return 1
}
ref=${REFERENCE:-$(pick "s3://$BUCKET/inputs/v3/results/mixed_replay_20261120_v3_clean/reference.json" "s3://$BUCKET/data/psi/frozen/reference.json")}
thr=${THRESHOLDS:-$(pick "s3://$BUCKET/inputs/v3/results/mixed_replay_20261120_v3_clean/thresholds.json" "s3://$BUCKET/data/psi/frozen/thresholds.json")}

token=$(curl -sf -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' || true)
itype=$(curl -sf -m 2 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-type || true)
case "$itype" in m7i-flex.large) default_price=0.0958 ;; *) default_price=0 ;; esac
price=${PRICE_PER_HOUR:-$default_price}

name=${tag}_${SPARK_CLUSTER:-cluster}_$(date -u +%Y%m%d_%H%M%S)
root=results/psi_dev/$name
dest=s3://$BUCKET/results/psi_dev/$name
mkdir -p "$root"
exec > >(tee -a "$root/run.log") 2>&1
sync_up() { aws s3 sync "$root" "$dest" --only-show-errors || true; }
finish() {
    local status=$?
    set +e
    [ -n "${syncer:-}" ] && kill "$syncer" 2>/dev/null
    echo "=== Exit status $status"
    $python - "$root/cluster.json" "${cluster_workers:-0}" "$price" "$itype" "${SPARK_CLUSTER:-}" "$status" <<'PY'
import json, sys
path, workers, price, itype, cluster, status = sys.argv[1:]
up_h = float(open("/proc/uptime").read().split()[0]) / 3600
nodes = int(workers) + 1
json.dump({"cluster": cluster, "instance_type": itype, "price_per_hour": float(price), "nodes": nodes,
           "master_uptime_h": round(up_h, 3), "ec2_usd": round(nodes * float(price) * up_h, 4),
           "ebs_usd": round(nodes * 30 * 0.08 / 730 * up_h, 4), "exit_status": int(status)}, open(path, "w"), indent=1)
PY
    $python spark/psi_dev_summary.py "$root/results.jsonl" "$root/cluster.json" > "$root/summary.md" 2>/dev/null && cat "$root/summary.md"
    aws s3 sync "$root" "$dest" --only-show-errors && echo "Results: $dest"
}
trap finish EXIT
( while sleep 300; do sync_up; done ) &
syncer=$!
echo "Cluster ${SPARK_CLUSTER:-?} ($itype at \$$price/h), commit $(git rev-parse --short HEAD)"
echo "store $store; reference $ref; thresholds $thr; trace $trace"
echo "workers: $workers; replicas: $replicas; repeats: $repeats; jobs in flight: $in_flight; schemes: $schemes"
{ lscpu; free -b; uname -a; } > "$root/host.txt" 2>&1 || true
$python -m pip freeze > "$root/pip-freeze.txt"

ui=http://${SPARK_MASTER_URL#spark://}; ui=${ui%:7077}:8080/json/
alive() { curl -sf -m 5 "$ui" | $python -c "import json,sys; print(sum(w['state']=='ALIVE' for w in json.load(sys.stdin)['workers']))" 2>/dev/null || echo 0; }
for _ in $(seq 90); do [ "$(alive)" -ge "$max_workers" ] && break; sleep 10; done
cluster_workers=$(alive)
echo "Workers alive: $cluster_workers (need $max_workers)"
[ "$cluster_workers" -ge "$max_workers" ] || { echo "not enough workers registered"; exit 1; }

common=(--store "$store" --reference "$ref" --thresholds "$thr" --trace "$trace")
echo "=== Validate inputs"
$python spark/psi_dev.py validate "${common[@]}" ${VALIDATE_ARGS:---strict-hashes} --out "$root/validation.json"

sync_up
run=(--repeats "$repeats" --cold-replicas $cold_replicas --truth-dir "$root/truth" --price-per-hour "$price"
     --out "$root/results.jsonl")
echo "=== Sequential reference on this host"
$python spark/psi_dev.py run "${common[@]}" --mode sequential --replicas $replicas --label sequential "${run[@]}"
sync_up
for scheme in $schemes; do
    reps=$replicas
    [ "$scheme" = 1x1 ] && reps=$latency_replicas
    for n in $workers; do
        echo "=== $n worker host(s), scheme $scheme, replicas $reps"
        spark-submit --master "$SPARK_MASTER_URL" --conf spark.driver.memory=3g spark/psi_dev.py run "${common[@]}" \
            --mode spark --workers "$n" --in-flight "$in_flight" --windows-per-job "${scheme%x*}" \
            --shards-per-task "${scheme#*x}" --executor-memory "${EXECUTOR_MEMORY:-5g}" --label "w$n-$scheme" \
            --replicas $reps "${run[@]}"
        sync_up
    done
done
