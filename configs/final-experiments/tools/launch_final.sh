#!/usr/bin/env bash
# Launch ONE final-evaluation deployment exactly as the EC2 smoke was launched (docs/plans/final-evaluation-handoff.md).
#
#   configs/final-experiments/tools/launch_final.sh CONFIG RUN_ID [--gang]
#
# 1. creates a run-scoped security group in the subnet's VPC: no inbound rules (default egress); with --gang a single
#    self-referencing all-traffic rule (Spark standalone gangs; no external ingress);
# 2. writes the approved copy results/aws-runner/<RUN_ID>/approved.yaml (git-ignored) with launch_enabled: true and
#    that group;
# 3. dry-run, expiry-setup (run-scoped IAM roles + Lambda), launch (detached). Logs next to the approved copy.
# RESUME_FROM=s3://cse542-g15/results/pipeline_runner/<old run id> imports that run's verified jobs (same ids and
# instance types; re-verified, not re-executed) and runs only the missing or failed ones.
# Needs a clean, committed tree (the scheduler pins HEAD) and AWS_PROFILE / AWS_REGION. Owner approval is the act of
# running it (approved 2026-11-30 for the final evaluation; aggregate authorization $35 including recovery).
set -euo pipefail
CONFIG=$1; RUN_ID=$2; GANG=${3:-}
PY=${PY:-$HOME/data/pipeline-runner/venv-mac/bin/python}
: "${AWS_PROFILE:?export AWS_PROFILE=cse542}" "${AWS_REGION:?export AWS_REGION=us-east-2}"
[ -z "$(git status --porcelain)" ] || { echo "working tree is dirty: commit first" >&2; exit 2; }
OUT=results/aws-runner/$RUN_ID
mkdir -p "$OUT"
SUBNET=$($PY -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))['run']['subnet'])" "$CONFIG")
VPC=$(aws ec2 describe-subnets --subnet-ids "$SUBNET" --query 'Subnets[0].VpcId' --output text)
SG=$(aws ec2 create-security-group --group-name "$RUN_ID" --vpc-id "$VPC" \
      --description "run-scoped group for $RUN_ID (final evaluation)" \
      --tag-specifications "ResourceType=security-group,Tags=[{Key=Project,Value=cse542-pipeline-runner},{Key=RunId,Value=$RUN_ID}]" \
      --query GroupId --output text)
if [ "$GANG" = "--gang" ]; then
  aws ec2 authorize-security-group-ingress --group-id "$SG" \
    --ip-permissions "IpProtocol=-1,UserIdGroupPairs=[{GroupId=$SG}]" >/dev/null
fi
echo "$SG" > "$OUT/security-group.txt"
$PY - "$CONFIG" "$OUT/approved.yaml" "$SG" <<'EOF'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
cfg['run']['launch_enabled'] = True
cfg['run']['security_group'] = sys.argv[3]
open(sys.argv[2], 'w').write('# APPROVED copy for one run (final evaluation); not committed.\n'
                             + yaml.safe_dump(cfg, sort_keys=False, width=120))
EOF
A="$PY -m scheduler.aws --config $OUT/approved.yaml --run-id $RUN_ID --python $PY${RESUME_FROM:+ --resume-from $RESUME_FROM}"
$A dry-run > "$OUT/dry-run.json" 2> "$OUT/dry-run.log"
$A expiry-setup --authorized-run-id "$RUN_ID" > "$OUT/expiry.json" 2> "$OUT/expiry-setup.log"
$A launch --authorized-run-id "$RUN_ID" > "$OUT/launch.json" 2> "$OUT/launch.log"
echo "launched $RUN_ID (security group $SG); records in $OUT"
