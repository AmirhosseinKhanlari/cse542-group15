#!/usr/bin/env bash
# Start, inspect or stop a Spark standalone cluster on EC2: one master plus N workers.
# Run from AWS CloudShell (or anywhere with the AWS CLI and permission to launch instances), in a clone of
# this repository. See docs/developer/aws-spark.md.
#
# Usage:
#   scripts/aws_spark_cluster.sh up N [--type T] [--hours H] [--autorun "BENCH ARGS"]
#       e.g. up 4 --autorun "--workers 1,2,4 --scales 1,10 --local"
#   scripts/aws_spark_cluster.sh up 4 --script aws_psi_dev_bench.sh --autorun "--workers 1,2,4"
#   scripts/aws_spark_cluster.sh up 0 --script aws_retrieval_bench.sh --autorun "--tag retrieval"
#   scripts/aws_spark_cluster.sh up 4 --hours 3 --script aws_rust_bench.sh --autorun "--hosts 4"
#       --script picks the autorun benchmark: aws_spark_bench.sh (default), aws_psi_dev_bench.sh (development
#       workload, handoff section 1), aws_retrieval_bench.sh (one instance, no workers) or aws_rust_bench.sh
#       (native Rust retrieval: no Spark daemons, coordinator on the master, workers reached over SSH).
#       Launch 1 master + N workers (default type m7i-flex.large, hard limit 4 h). With --autorun the master
#       runs scripts/aws_spark_bench.sh BENCH ARGS when ready, uploads the results and powers off; the
#       workers follow within ~10 minutes. Prints the cluster id.
#   scripts/aws_spark_cluster.sh status [CLUSTER]   instances of one cluster (default: all spark clusters)
#   scripts/aws_spark_cluster.sh down CLUSTER       terminate every instance of a cluster
# Environment: BUCKET (cse542-g15), BRANCH (current branch), CODE (code/$BRANCH.bundle), AWS_REGION (us-east-2),
#   PROFILE (instance profile, cse542-ec2), SG_NAME (security group, cse542-spark),
#   WORKER_CORES (2), WORKER_MEMORY (6g).
set -euo pipefail
cd "$(dirname "$0")/.."

export AWS_REGION=${AWS_REGION:-us-east-2}
BUCKET=${BUCKET:-cse542-g15}
BRANCH=${BRANCH:-$(git branch --show-current)}
CODE=${CODE:-code/$BRANCH.bundle}
PROFILE=${PROFILE:-cse542-ec2}
SG_NAME=${SG_NAME:-cse542-spark}
WORKER_CORES=${WORKER_CORES:-2}
WORKER_MEMORY=${WORKER_MEMORY:-6g}

usage() { sed -n '2,25p' "$0"; exit 2; }

security_group() {
    local vpc sg
    vpc=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
    sg=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$SG_NAME" Name=vpc-id,Values="$vpc" \
        --query 'SecurityGroups[0].GroupId' --output text)
    if [ "$sg" = None ]; then
        sg=$(aws ec2 create-security-group --group-name "$SG_NAME" --vpc-id "$vpc" \
            --description "Spark cluster: all traffic between members, SSH for EC2 Instance Connect" \
            --query GroupId --output text)
        aws ec2 authorize-security-group-ingress --group-id "$sg" \
            --ip-permissions "IpProtocol=-1,UserIdGroupPairs=[{GroupId=$sg}]" >/dev/null
        aws ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr 0.0.0.0/0 >/dev/null
    fi
    echo "$sg"
}

render() {   # render ROLE MASTER_IP -> user data on stdout
    python3 - "$1" "$2" <<'EOF'
import os, sys
role, master_ip = sys.argv[1:3]
text = open("scripts/aws_spark_node.sh").read()
values = {"ROLE": role, "MASTER_IP": master_ip, "CLUSTER": os.environ["CLUSTER"], "BUCKET": os.environ["BUCKET"],
          "CODE": os.environ["CODE"], "BRANCH": os.environ["BRANCH"], "MAX_HOURS": os.environ["HOURS"], "REGION": os.environ["AWS_REGION"],
          "WORKER_CORES": os.environ["WORKER_CORES"], "WORKER_MEMORY": os.environ["WORKER_MEMORY"],
          "AUTORUN": os.environ.get("AUTORUN", "") if role == "master" else "",
          "SCRIPT": os.environ.get("SCRIPT", "aws_spark_bench.sh"),
          "NATIVE": "1" if os.environ.get("SCRIPT") == "aws_rust_bench.sh" else "0",
          # locked core + spark pins from uv.lock (formerly spark/ and flow-retrieval requirement files)
          "REQUIREMENTS": __import__("subprocess").run([sys.executable, "-m", "scheduler", "pins", "--groups", "spark"],
                                                       capture_output=True, text=True, check=True).stdout.strip()}
for key, value in values.items():
    text = text.replace(f"__{key}__", value)
import re
left = [m for line in text.splitlines() if not line.lstrip().startswith("#") for m in re.findall(r"__[A-Z_]+__", line)]
assert not left, f"unrendered placeholders: {left}"
sys.stdout.write(text)
EOF
}

launch() {   # launch ROLE COUNT MASTER_IP SUBNET -> instance ids
    local role=$1 count=$2 master_ip=$3 subnet=$4 userdata
    userdata=$(mktemp)
    render "$role" "$master_ip" > "$userdata"
    local args=(--image-id "$AMI" --instance-type "$TYPE" --count "$count"
        --iam-instance-profile Name="$PROFILE" --security-group-ids "$SG"
        --instance-initiated-shutdown-behavior terminate --user-data "file://$userdata"
        --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3,DeleteOnTermination=true}'
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=spark-$CLUSTER-$role},{Key=Cluster,Value=$CLUSTER},{Key=Role,Value=$role}]"
        --query 'Instances[].[InstanceId,PrivateIpAddress,SubnetId]' --output text)
    [ -n "$subnet" ] && args+=(--subnet-id "$subnet")
    aws ec2 run-instances "${args[@]}"
    rm -f "$userdata"
}

cmd=${1:-}; shift || true
case "$cmd" in
    up)
        N=${1:?usage: up N}; shift
        TYPE=m7i-flex.large; HOURS=4; AUTORUN=; SCRIPT=aws_spark_bench.sh
        while [ $# -gt 0 ]; do
            case "$1" in
                --type) TYPE=$2; shift 2 ;;
                --hours) HOURS=$2; shift 2 ;;
                --autorun) AUTORUN=$2; shift 2 ;;
                --script) SCRIPT=$2; shift 2 ;;
                *) usage ;;
            esac
        done
        case "$AUTORUN" in *[\"\'\$\`\\]*) echo "--autorun: no quotes, \$, backticks or backslashes (use comma lists)" >&2; exit 2 ;; esac
        case "$SCRIPT" in aws_spark_bench.sh|aws_psi_dev_bench.sh|aws_retrieval_bench.sh|aws_rust_bench.sh) ;;
            *) echo "--script: aws_spark_bench.sh, aws_psi_dev_bench.sh, aws_retrieval_bench.sh or aws_rust_bench.sh" >&2; exit 2 ;; esac
        CLUSTER=spark-$(date -u +%m%d-%H%M)
        export CLUSTER BUCKET CODE BRANCH HOURS WORKER_CORES WORKER_MEMORY AUTORUN SCRIPT
        aws s3 ls "s3://$BUCKET/$CODE" >/dev/null || { echo "s3://$BUCKET/$CODE not found: publish the branch first" >&2; exit 1; }
        AMI=$(aws ssm get-parameter --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
            --query Parameter.Value --output text)
        SG=$(security_group)
        read -r MASTER_ID MASTER_IP SUBNET < <(launch master 1 "" "")
        if [ -z "${MASTER_ID:-}" ] || [ -z "${MASTER_IP:-}" ]; then echo "master launch failed" >&2; exit 1; fi
        echo "master  $MASTER_ID  $MASTER_IP  ($SUBNET)"
        if [ "$N" = 0 ]; then
            workers_out=
        elif ! workers_out=$(launch worker "$N" "$MASTER_IP" "$SUBNET"); then
            echo "worker launch failed (vCPU quota or instance-type limit?); terminating the master" >&2
            aws ec2 terminate-instances --instance-ids "$MASTER_ID" >/dev/null
            exit 1
        fi
        [ -n "$workers_out" ] && echo "$workers_out" | while read -r id ip _; do echo "worker  $id  $ip"; done
        echo
        echo "Cluster $CLUSTER: 1 master + $N x $TYPE, hard limit $HOURS h (Spark master spark://$MASTER_IP:7077)."
        echo "Setup takes ~5 minutes. Connect to the master with EC2 Instance Connect; progress is in"
        echo "/var/log/cloud-init-output.log. Stop everything with: scripts/aws_spark_cluster.sh down $CLUSTER"
        ;;
    status)
        filter=(Name=tag-key,Values=Cluster)
        [ -n "${1:-}" ] && filter=(Name=tag:Cluster,Values="$1")
        aws ec2 describe-instances --filters "${filter[@]}" \
            Name=instance-state-name,Values=pending,running,stopping,shutting-down \
            --query 'Reservations[].Instances[].[Tags[?Key==`Cluster`]|[0].Value,Tags[?Key==`Role`]|[0].Value,InstanceId,InstanceType,State.Name,PrivateIpAddress,LaunchTime]' \
            --output table
        ;;
    down)
        CLUSTER=${1:?usage: down CLUSTER}
        ids=$(aws ec2 describe-instances --filters Name=tag:Cluster,Values="$CLUSTER" \
            Name=instance-state-name,Values=pending,running,stopping,stopped \
            --query 'Reservations[].Instances[].InstanceId' --output text)
        if [ -z "$ids" ]; then echo "no running instances in $CLUSTER"; exit 0; fi
        aws ec2 terminate-instances --instance-ids $ids --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text
        ;;
    *) usage ;;
esac
