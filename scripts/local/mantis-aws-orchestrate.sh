#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
MODE=${1:---dry-run}
PROFILE=${AWS_PROFILE:-cse542}
REGION=us-east-2
RUN=aws-mantis-ab-20261128T232246Z

if [[ $(uname -s) != Darwin ]]; then echo 'FAIL: local orchestrator requires macOS' >&2; exit 70; fi
aws --profile "$PROFILE" sts get-caller-identity --query Account --output text >/dev/null

case "$MODE" in
  --dry-run) bash scripts/ec2_mantis_native_launch.sh --dry-run ;;
  --launch) bash scripts/ec2_mantis_native_launch.sh --launch ;;
  --cleanup)
    [[ $# == 3 ]] || { echo 'usage: ... --cleanup INSTANCE_A INSTANCE_B' >&2; exit 2; }
    A=$2 B=$3
    aws --profile "$PROFILE" --region "$REGION" ec2 terminate-instances --instance-ids "$A" "$B"
    aws --profile "$PROFILE" --region "$REGION" ec2 describe-instances --instance-ids "$A" "$B" --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output table
    aws --profile "$PROFILE" --region "$REGION" ec2 describe-volumes --filters Name=tag:RunId,Values="$RUN" --query 'Volumes[].[VolumeId,State,Attachments[0].InstanceId]' --output table
    aws --profile "$PROFILE" --region "$REGION" ec2 describe-addresses --query 'Addresses[].[AllocationId,InstanceId,PublicIp]' --output table
    ;;
  *) echo 'usage: macOS script {--dry-run|--launch|--cleanup IDA IDB}' >&2; exit 2 ;;
esac
