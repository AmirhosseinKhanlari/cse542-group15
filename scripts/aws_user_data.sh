#!/bin/bash
# EC2 user data for an unattended run. Paste this file into Launch instance > Advanced details > User data
# and edit the settings below. Launch with IAM instance profile cse542-ec2 and "Shutdown behavior:
# Terminate". The instance installs everything, runs one job of scripts/aws_run.sh as user ubuntu,
# uploads the run folder to S3 and terminates itself, also when something fails.
# Progress while it runs: connect and `tail -f /var/log/cloud-init-output.log`. See docs/developer/aws.md.

BUCKET=cse542-g15
CODE=code/aws-run.bundle   # code bundle in S3 (scripts/aws_publish.sh code)
BRANCH=aws-run             # branch inside the bundle
JOB=all                    # smoke | all | step1 | step2 | checkpoint | cost_benchmark | feature_sets | ...
JOB_ARGS=""                # options passed on to the job's script, e.g. "--cache off"
INPUTS=inputs/v3           # frozen inputs in S3 (scripts/aws_publish.sh inputs)
RUN_BY=aws                 # results land in s3://$BUCKET/results/$RUN_BY/
PRICE_PER_HOUR=""          # blank: looked up for known instance types
MAX_HOURS=8                # hard limit: the instance powers off after this many hours whatever happens
KEEP_ALIVE=0               # 1: do not power off at the end (for debugging; terminate it yourself)

set -euxo pipefail
shutdown -h +$((MAX_HOURS * 60))
finish() { if [ "$KEEP_ALIVE" != 1 ]; then shutdown -h +1; fi; }
trap finish EXIT

apt-get update -y
apt-get install -y python3-venv python3-pip unzip git
curl -sS https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscliv2.zip
unzip -q /tmp/awscliv2.zip -d /tmp && /tmp/aws/install

sudo -u ubuntu -H env BUCKET="$BUCKET" CODE="$CODE" BRANCH="$BRANCH" JOB="$JOB" JOB_ARGS="$JOB_ARGS" \
    INPUTS="$INPUTS" RUN_BY="$RUN_BY" PRICE_PER_HOUR="$PRICE_PER_HOUR" bash -euxo pipefail -c '
cd ~
aws s3 cp "s3://$BUCKET/$CODE" repo.bundle --only-show-errors
git clone -q -b "$BRANCH" repo.bundle cse542-group15
cd cse542-group15
# The environment lives outside the clone, so the run counts as a clean checkout.
python3 -m venv ~/venv
. ~/venv/bin/activate
# requirements-lock.txt (pip freeze of the reference machine) pins exact versions, so a run reproduces
# local results; requirements.txt only gives lower bounds.
if [ -f requirements-lock.txt ]; then pip install -q -r requirements-lock.txt; else pip install -q -r requirements.txt; fi
pip freeze > ~/pip-freeze.txt
[ -n "$PRICE_PER_HOUR" ] || unset PRICE_PER_HOUR
scripts/aws_run.sh "$JOB" $JOB_ARGS
'
