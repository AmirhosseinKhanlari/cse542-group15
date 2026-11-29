#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
MODE=${1:---dry-run}
PROFILE=${AWS_PROFILE:-cse542}
REGION=us-east-2
RUN=${RUN_ID:-aws-mantis-ab-$(date -u +%Y%m%dT%H%M%SZ)}

if [[ $(uname -s) != Darwin ]]; then echo 'FAIL: local orchestrator requires macOS' >&2; exit 70; fi
aws --profile "$PROFILE" sts get-caller-identity --query Account --output text >/dev/null

case "$MODE" in
  --dry-run) RUN_ID="$RUN" bash scripts/ec2_mantis_native_launch.sh --dry-run ;;
  --launch)
    echo 'FAIL CLOSED: end-to-end provisioning, watchdog, image transfer and S3 result collection are not yet wired into this entry point. Use --dry-run only; no instance was started.' >&2
    exit 78
    ;;
  --cleanup)
    [[ $# == 3 ]] || { echo 'usage: ... --cleanup INSTANCE_A INSTANCE_B' >&2; exit 2; }
    A=$2 B=$3
    [[ $A != "$B" ]] || { echo 'cleanup requires two distinct instance IDs' >&2; exit 2; }
    CHECK=$(aws --profile "$PROFILE" --region "$REGION" ec2 describe-instances --instance-ids "$A" "$B" --output json)
    printf '%s' "$CHECK" | python3 -c 'import json,sys; run=sys.argv[1]; ins=[i for r in json.load(sys.stdin)["Reservations"] for i in r["Instances"]]; assert len(ins)==2 and all(any(t["Key"]=="RunId" and t["Value"]==run for t in i.get("Tags",[])) for i in ins), "Refusing to terminate IDs not tagged for this run"' "$RUN"
    aws --profile "$PROFILE" --region "$REGION" ec2 terminate-instances --instance-ids "$A" "$B"
    aws --profile "$PROFILE" --region "$REGION" ec2 describe-instances --instance-ids "$A" "$B" --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output table
    aws --profile "$PROFILE" --region "$REGION" ec2 describe-volumes --filters Name=tag:RunId,Values="$RUN" --query 'Volumes[].[VolumeId,State,Attachments[0].InstanceId]' --output table
    aws --profile "$PROFILE" --region "$REGION" ec2 describe-addresses --query 'Addresses[].[AllocationId,InstanceId,PublicIp]' --output table
    ;;
  *) echo 'usage: macOS script {--dry-run|--launch|--cleanup IDA IDB}' >&2; exit 2 ;;
esac
