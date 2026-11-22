#!/usr/bin/env bash
# Run the update experiments on an EC2 instance, with inputs from S3, and upload the results.
# Run on the instance from the repository root (cloned from the bundle in S3; see docs/developer/aws.md).
#
# Usage: BUCKET=cse542-g15-drift scripts/aws_run.sh [all|benchmark|step2|smoke]
#   all        every update experiment with the cache off (about 1-1.5 h on 8 vCPUs), then cost_benchmark
#   benchmark  only scripts/cost_benchmark.sh (placeholder labels)
#   step2      only scripts/step2.sh with the cache off
#   smoke      checks only: inputs, hashes, check_data.sh and test.sh (minutes; run this first)
# Environment:
#   BUCKET            S3 bucket (required)
#   INPUTS            S3 prefix of the inputs (default inputs/v3)
#   PRICE_PER_HOUR    instance price in USD per hour (default: looked up for common types below)
#   SHUTDOWN=1        power the instance off when done (set "Shutdown behavior: Terminate" at launch)
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:-smoke}
: "${BUCKET:?set BUCKET, e.g. BUCKET=cse542-g15-drift}"
inputs=${INPUTS:-inputs/v3}

# Instance type through the metadata service (IMDSv2); "local" when not on EC2.
token=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token \
    -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' || true)
itype=$(curl -s -m 2 -H "X-aws-ec2-metadata-token: $token" \
    http://169.254.169.254/latest/meta-data/instance-type || true)
itype=${itype:-local}

# On-demand Linux prices in us-east-1 (checked 2026-11-21); override with PRICE_PER_HOUR for spot or other types.
case "$itype" in
    c6i.xlarge)  default_price=0.17 ;;
    c6i.2xlarge) default_price=0.34 ;;
    c6i.4xlarge) default_price=0.68 ;;
    c6i.8xlarge) default_price=1.36 ;;
    *)           default_price= ;;
esac
price=${PRICE_PER_HOUR:-$default_price}
: "${price:?unknown instance type $itype: set PRICE_PER_HOUR}"

stamp=$(date +%Y%m%d_%H%M%S)
root=results/aws_${itype}_${stamp}
mkdir -p "$root"
log="$root/run.log"
exec > >(tee -a "$log") 2>&1
echo "Instance $itype at \$$price/h; commit $(git rev-parse --short HEAD); mode $mode; $(nproc) CPUs"

echo "=== Inputs from s3://$BUCKET/$inputs"
aws s3 cp "s3://$BUCKET/$inputs/flows_sorted.parquet" data-cleaning/output/flows_sorted.parquet --only-show-errors
aws s3 cp "s3://$BUCKET/$inputs/app_disjoint.joblib" results/app_disjoint.joblib --only-show-errors
aws s3 cp "s3://$BUCKET/$inputs/SHA256SUMS" "$root/SHA256SUMS" --only-show-errors
# Optional: the v3 detector thresholds, used only for the "initial thresholds equal" check in step 2.
aws s3 cp "s3://$BUCKET/$inputs/thresholds.json" results/mixed_replay_20261120_v3_clean/thresholds.json \
    --only-show-errors 2>/dev/null || echo "(no thresholds.json in S3; step 2 skips that check)"

echo "=== Hashes"
sed -e 's#  flows_sorted.parquet#  data-cleaning/output/flows_sorted.parquet#' \
    -e 's#  app_disjoint.joblib#  results/app_disjoint.joblib#' "$root/SHA256SUMS" | sha256sum -c -

echo "=== Checks"
scripts/check_data.sh
scripts/test.sh

started=$SECONDS
case "$mode" in
    smoke) ;;
    benchmark)
        OUTPUT="$root/cost_benchmark" scripts/cost_benchmark.sh placeholder ;;
    step2)
        OUTPUT="$root/step2" scripts/step2.sh --cache off ;;
    all)
        OUTPUT="$root/experiments" scripts/all_update_experiments.sh --cache off
        OUTPUT="$root/cost_benchmark" scripts/cost_benchmark.sh placeholder ;;
    *) echo "usage: $0 [all|benchmark|step2|smoke]" >&2; exit 2 ;;
esac
elapsed=$((SECONDS - started))
echo "=== Experiments took $elapsed s (about \$$(python3 -c "print(round($elapsed / 3600 * $price, 3))") of instance time)"

if [ "$mode" != smoke ]; then
    python3 scripts/aws_cost.py "$root" --price-per-hour "$price" --instance "$itype" | tee "$root/cost.md"
fi

echo "=== Upload to s3://$BUCKET/$root"
aws s3 sync "$root" "s3://$BUCKET/$root" --only-show-errors
echo "Done. Download with: aws s3 sync s3://$BUCKET/$root $root"

if [ "${SHUTDOWN:-0}" = 1 ]; then
    sudo shutdown -h +1
fi
