#!/usr/bin/env bash
# Run one experiment job on an EC2 instance: fetch and verify the frozen inputs from S3, run the checks,
# run the job, write a cost table, and upload the run folder to S3 (also when something fails).
# Run from a clone of the repository on the instance; see docs/developer/aws.md.
#
# Usage: BUCKET=cse542-g15 scripts/aws_run.sh JOB [options passed on to the job's script]
#   smoke   inputs, hashes, check_data.sh and test.sh only (minutes; run this first on a new machine)
#   all     all_update_experiments.sh --cache off, then cost_benchmark.sh placeholder
#   NAME    any experiment wrapper scripts/NAME.sh that writes to $OUTPUT, e.g.
#           step1, step2, checkpoint, cost_benchmark, detector_baseline, feature_sets
# Environment:
#   BUCKET          S3 bucket (required)
#   INPUTS          S3 prefix of the frozen inputs, holding SHA256SUMS (default inputs/v3)
#   RUN_BY          results/ subfolder in S3 for this run (default aws)
#   PRICE_PER_HOUR  instance price in USD per hour (default: looked up below; required for other types)
#   SKIP_TESTS=1    skip test.sh (inputs, hashes and check_data.sh still run)
#   SHUTDOWN=1      power the instance off at the end (launch with "Shutdown behavior: Terminate")
set -euo pipefail
cd "$(dirname "$0")/.."

job=${1:-smoke}
if [ $# -gt 0 ]; then shift; fi
: "${BUCKET:?set BUCKET, e.g. BUCKET=cse542-g15}"
inputs=${INPUTS:-inputs/v3}
run_by=${RUN_BY:-aws}

case "$job" in
    smoke|all) script= ;;
    aws_*|test|test_integration|update_expected|cache|compare|report|check_data|demo_synthetic)
        echo "'$job' is not an experiment job" >&2; exit 2 ;;
    *)
        script=scripts/$job.sh
        if [ ! -x "$script" ]; then echo "no executable $script" >&2; exit 2; fi
        if ! grep -q 'OUTPUT' "$script"; then echo "$script does not write to \$OUTPUT" >&2; exit 2; fi ;;
esac

# Instance type through the metadata service (IMDSv2); "local" when not on EC2.
token=$(curl -sf -m 2 -X PUT http://169.254.169.254/latest/api/token \
    -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' || true)
itype=$(curl -sf -m 2 -H "X-aws-ec2-metadata-token: $token" \
    http://169.254.169.254/latest/meta-data/instance-type || true)
[[ $itype =~ ^[a-z0-9-]+\.[a-z0-9]+$ ]] || itype=local

# On-demand Linux prices, USD per hour, us-east-1/us-east-2 (checked 2026-11-21). Spot or other types:
# set PRICE_PER_HOUR. m7i-flex.large (2 vCPU, 8 GiB) is allowed on the AWS Free plan and fits step 2.
case "$itype" in
    m7i-flex.large) default_price=0.0958 ;;
    c6i.xlarge)     default_price=0.17 ;;
    c6i.2xlarge)    default_price=0.34 ;;
    c6i.4xlarge)    default_price=0.68 ;;
    c6i.8xlarge)    default_price=1.36 ;;
    *)              default_price= ;;
esac
price=${PRICE_PER_HOUR:-$default_price}
: "${price:?unknown instance type $itype: set PRICE_PER_HOUR}"

name=${job}_${itype}_$(date -u +%Y%m%d_%H%M%S)
root=results/aws/$name
dest=s3://$BUCKET/results/$run_by/$name
mkdir -p "$root"
exec > >(tee -a "$root/run.log") 2>&1
started=$SECONDS

finish() {
    local status=$?
    set +e
    local elapsed=$((SECONDS - started))
    python3 - "$root/aws_run.json" "$job" "$itype" "$price" "$inputs" "$status" "$elapsed" <<'EOF'
import json, subprocess, sys
path, job, itype, price, inputs, status, elapsed = sys.argv[1:8]
git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True).stdout.strip()
json.dump({'job': job, 'instance_type': itype, 'price_per_hour': float(price), 'inputs': inputs,
           'exit_status': int(status), 'elapsed_seconds': int(elapsed), 'commit': git('rev-parse', 'HEAD'),
           'branch': git('rev-parse', '--abbrev-ref', 'HEAD'), 'dirty': bool(git('status', '--porcelain'))},
          open(path, 'w'), indent=2)
EOF
    echo "=== Exit status $status after $elapsed s (about \$$(python3 -c "print(round($elapsed / 3600 * $price, 3))") of instance time)"
    echo "=== Upload to $dest"
    aws s3 sync "$root" "$dest" --only-show-errors && echo "Download with: aws s3 sync $dest $root"
    if [ "${SHUTDOWN:-0}" = 1 ]; then sudo shutdown -h +1; fi
}
trap finish EXIT

echo "Job $job on $itype at \$$price/h; commit $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD)); $(nproc) CPUs; inputs $inputs"

echo "=== Inputs from s3://$BUCKET/$inputs"
# SHA256SUMS lists "<sha256>  <repository path>"; each file is stored at s3://$BUCKET/$inputs/<repository path>.
aws s3 cp "s3://$BUCKET/$inputs/SHA256SUMS" "$root/SHA256SUMS" --only-show-errors
while read -r sum path; do
    [ -n "$path" ] || continue
    case "$path" in /*|*..*) echo "unsafe path in SHA256SUMS: $path" >&2; exit 2 ;; esac
    aws s3 cp "s3://$BUCKET/$inputs/$path" "$path" --only-show-errors
done < "$root/SHA256SUMS"
sha256sum -c "$root/SHA256SUMS"

# The frozen setup's data and model paths must be among the verified inputs.
python3 - "$root/SHA256SUMS" <<'EOF'
import sys, yaml
listed = {line.split(maxsplit=1)[1].strip() for line in open(sys.argv[1]) if line.strip()}
needed = yaml.safe_load(open('configs/drift_experiment.yaml'))['inputs']
missing = [needed[k] for k in ('data', 'model') if needed[k] not in listed]
if missing:
    sys.exit(f'configs/drift_experiment.yaml needs {missing}, which are not in SHA256SUMS: publish new inputs')
EOF

# Record the exact package versions next to the results.
python3 -m pip freeze > "$root/pip-freeze.txt" 2>/dev/null || true

echo "=== Checks"
scripts/check_data.sh
if [ "${SKIP_TESTS:-0}" != 1 ]; then scripts/test.sh; fi

case "$job" in
    smoke) ;;
    all)
        OUTPUT="$root/experiments" scripts/all_update_experiments.sh --cache off "$@"
        OUTPUT="$root/cost_benchmark" scripts/cost_benchmark.sh placeholder ;;
    *)
        OUTPUT="$root/$job" "$script" "$@" ;;
esac

if [ "$job" != smoke ]; then
    python3 scripts/aws_cost.py "$root" --price-per-hour "$price" --instance "$itype" | tee "$root/cost.md"
fi
