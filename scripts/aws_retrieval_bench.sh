#!/usr/bin/env bash
# Exact flow retrieval on one EC2 instance (docs/plans/flow-retrieval-agent-handoff.md sections 2-3): the
# representative subset (1,000 and 30,000 rows, existing `trial` command), then fixed memory budgets on verified
# synthetic copies of the 30,000-row reference (experiments/retrieval_scaling.py). Uploads the results.
# Run on an instance started by `scripts/aws_spark_cluster.sh up 0 --script aws_retrieval_bench.sh`, from the
# repository root, as a user with passwordless sudo (for the cgroup memory limits). See docs/developer/aws-spark.md.
#
# Usage: scripts/aws_retrieval_bench.sh [--factors 1,2,4,8,16,32] [--queries 2000] [--budgets 256,512,1024,2048]
#                                       [--budget-queries 200] [--subset-only] [--scaled-timing] [--tag NAME]
# Environment: BUCKET (cse542-g15), WORKLOAD (S3 folder holding workload.npz, workload.json, verified.json;
#   default s3://$BUCKET/inputs/retrieval/flow_retrieval_workload_extended_20261125), PRICE_PER_HOUR.
# Steps: (1) the handoff's hash check of the transferred workload, (2) a fresh `verify` on this host, (3) the
# 18-trial subset after the receiving certificate is checked against the sender's (the completed Mac matrix is not
# repeated), (4) scaled verification, (5) cgroup memory budgets; (6) scaled timing only with --scaled-timing.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /etc/profile.d/spark.sh ] && . /etc/profile.d/spark.sh

factors=1,2,4,8,16,32; queries=2000; budgets=256,512,1024,2048; budget_queries=200; extend=1; timing=0; tag=retrieval
while [ $# -gt 0 ]; do
    case "$1" in
        --factors) factors=$2; shift 2 ;;
        --queries) queries=$2; shift 2 ;;
        --budgets) budgets=$2; shift 2 ;;
        --budget-queries) budget_queries=$2; shift 2 ;;
        --subset-only) extend=0; shift ;;
        --scaled-timing) timing=1; shift ;;
        --tag) tag=$2; shift 2 ;;
        *) sed -n '2,13p' "$0"; exit 2 ;;
    esac
done
: "${BUCKET:?set BUCKET}"
workload=${WORKLOAD:-s3://$BUCKET/inputs/retrieval/flow_retrieval_workload_extended_20261125}
factors=${factors//,/ }; budgets=${budgets//,/ }

token=$(curl -sf -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' || true)
itype=$(curl -sf -m 2 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-type || true)
case "$itype" in m7i-flex.large) default_price=0.0958 ;; *) default_price=0 ;; esac
price=${PRICE_PER_HOUR:-$default_price}

name=${tag}_${itype:-local}_$(date -u +%Y%m%d_%H%M%S)
root=results/retrieval/$name
dest=s3://$BUCKET/results/retrieval/$name
mkdir -p "$root"
exec > >(tee -a "$root/run.log") 2>&1
finish() {
    local status=$?
    set +e
    echo "=== Exit status $status"
    python3 - "$root/instance.json" "$price" "$itype" "$status" <<'PY'
import json, sys
path, price, itype, status = sys.argv[1:]
up_h = float(open("/proc/uptime").read().split()[0]) / 3600
json.dump({"instance_type": itype, "price_per_hour": float(price), "uptime_h": round(up_h, 3),
           "ec2_usd": round(float(price) * up_h, 4), "ebs_usd": round(30 * 0.08 / 730 * up_h, 4),
           "exit_status": int(status)}, open(path, "w"), indent=1)
PY
    # Keep every JSON record and the original matrix's per-trial layouts (small); scaled layouts are not kept.
    aws s3 sync "$root" "$dest" --only-show-errors --exclude "*/workload.npz" && echo "Results: $dest"
}
trap finish EXIT
echo "Instance $itype at \$$price/h; commit $(git rev-parse --short HEAD); workload $workload"
echo "factors: $factors; queries: $queries; budgets MiB: $budgets ($budget_queries queries)"

# The handoff's pinned environment, separate from the Spark venv.
if [ ! -x "$HOME/retrieval-venv/bin/python" ]; then
    python3 -m venv "$HOME/retrieval-venv"
    "$HOME/retrieval-venv/bin/pip" install -q -r experiments/requirements-flow-retrieval.txt
fi
py=$HOME/retrieval-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
"$py" -m pip freeze > "$root/pip-freeze.txt"
{ lscpu; free -b; uname -a; } > "$root/host.txt" 2>&1 || true
"$py" -m unittest tests.test_flow_retrieval tests.test_retrieval_scaling

# (1) Transferred workload: the hashes recorded in the handoff.
src=$root/transferred; mkdir -p "$src"
aws s3 cp "$workload/" "$src/" --recursive --only-show-errors
"$py" - "$src" <<'PY'
import hashlib, sys
from pathlib import Path
expected = {"workload.npz": "2f85c844d26aded451ca139aa51d6386b63e4114f04bb9e19012cf19d7b7b0fc",
            "verified.json": "b028b41cac74757b758209392d71f3ff3886b532678e6aab224b8afe10f7c426"}
for name, digest in expected.items():
    got = hashlib.sha256((Path(sys.argv[1]) / name).read_bytes()).hexdigest()
    print(name, got, "OK" if got == digest else "MISMATCH")
    if got != digest:
        sys.exit(f"{name}: SHA-256 {got} is not the handoff's {digest}")
PY

# (2) Fresh verification on this host, in a copy without the sender's certificate.
work=$root/workload; mkdir -p "$work"
cp "$src/workload.npz" "$src/workload.json" "$work/"
"$py" -m experiments.benchmark_flow_retrieval verify "$work"

# (3) The representative subset: 1,000 and 30,000 rows x 3 methods x 3 repeats, rotated order.
echo "=== EC2 subset"
"$py" -m experiments.retrieval_scaling subset "$work" "$root/subset" --sender-certificate "$src/verified.json"

if [ "$extend" = 1 ]; then
    # (4) Verified synthetic copies of the 30,000-row reference: a load large enough for the budgets.
    echo "=== Scaled verification"
    "$py" -m experiments.retrieval_scaling verify "$work" --factors $factors --queries "$queries"
    # (5) Fixed memory budgets (cgroup MemoryMax, swap off, limits read back), one trial per budget/method/size.
    echo "=== Memory budgets"
    "$py" -m experiments.retrieval_scaling budget "$work" "$root/budget" --factors $factors \
        --queries "$budget_queries" --budgets-mib $budgets --enforce cgroup
    if [ "$timing" = 1 ]; then
        echo "=== Scaled timing"
        "$py" -m experiments.retrieval_scaling benchmark "$work" "$root/scaled" --factors $factors --queries "$queries"
    fi
fi
"$py" scripts/retrieval_summary.py "$root" > "$root/summary.md" && cat "$root/summary.md"
