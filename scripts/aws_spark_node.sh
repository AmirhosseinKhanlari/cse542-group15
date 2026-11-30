#!/bin/bash
# EC2 user data for one Spark standalone node. Do not paste this by hand: scripts/aws_spark_cluster.sh fills
# in the __PLACEHOLDERS__ and the package list, and launches the master and the workers with it.
#
# Every node: hard power-off after MAX_HOURS, Java 17, Python venv /opt/venv with the locked core + spark pins (uv.lock, rendered by aws_spark_cluster.sh).
# Master: Spark master on :7077 (UI :8080); clones the code bundle to /home/ubuntu/cse542-group15; with
#         AUTORUN set, runs scripts/$SCRIPT $AUTORUN (default aws_spark_bench.sh) and then powers off.
# Worker: Spark worker registered with the master; powers off when the master has been unreachable for
#         10 minutes (so stopping or terminating the master ends the whole cluster).
# Native mode (NATIVE=1, set for aws_rust_bench.sh): no Spark daemons; every node clones the bundle; the master
#         creates a cluster SSH key and publishes its public half under s3://BUCKET/clusters/CLUSTER/; each worker
#         installs it and registers its private IP there; workers watch the master's SSH port instead of 7077.
# Progress: /var/log/cloud-init-output.log on each node.

ROLE=__ROLE__
CLUSTER=__CLUSTER__
MASTER_IP=__MASTER_IP__
BUCKET=__BUCKET__
REGION=__REGION__
CODE=__CODE__
BRANCH=__BRANCH__
MAX_HOURS=__MAX_HOURS__
WORKER_CORES=__WORKER_CORES__
WORKER_MEMORY=__WORKER_MEMORY__
AUTORUN="__AUTORUN__"
SCRIPT=__SCRIPT__
NATIVE=__NATIVE__

set -euxo pipefail
# Hard limit; the master gets 30 more minutes so it can still upload results if the workers time out.
if [ "$ROLE" = master ]; then shutdown -h +$((MAX_HOURS * 60 + 30)); else shutdown -h +$((MAX_HOURS * 60)); fi

token=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
MY_IP=$(curl -s -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/local-ipv4)
[ "$ROLE" = master ] && MASTER_IP=$MY_IP

apt-get update -y
apt-get install -y openjdk-17-jre-headless python3-venv python3-pip unzip git
[ "$NATIVE" = 1 ] && apt-get install -y build-essential
python3 -m venv /opt/venv
cat > /opt/requirements-spark.txt <<'REQUIREMENTS'
__REQUIREMENTS__
REQUIREMENTS
/opt/venv/bin/pip install -q -r /opt/requirements-spark.txt

cat > /etc/profile.d/spark.sh <<EOF
export PATH=/opt/venv/bin:\$PATH
export PYSPARK_PYTHON=/opt/venv/bin/python
export SPARK_MASTER_URL=spark://$MASTER_IP:7077
export SPARK_CLUSTER=$CLUSTER
export BUCKET=$BUCKET
export AWS_REGION=$REGION AWS_DEFAULT_REGION=$REGION
EOF
SPARK_CLASS=/opt/venv/bin/spark-class
SPARK_HOME=$(/opt/venv/bin/python -c 'import os, pyspark; print(os.path.dirname(pyspark.__file__))')
ENV=(--setenv=PYSPARK_PYTHON=/opt/venv/bin/python --setenv=SPARK_HOME="$SPARK_HOME" --setenv=AWS_REGION="$REGION")

if [ "$ROLE" = master ] || [ "$NATIVE" = 1 ]; then
    curl -sS https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscliv2.zip
    unzip -q /tmp/awscliv2.zip -d /tmp && /tmp/aws/install
    sudo -u ubuntu -H bash -euxo pipefail -c "
        cd ~ && aws s3 cp s3://$BUCKET/$CODE repo.bundle --only-show-errors
        git clone -q -b $BRANCH repo.bundle cse542-group15"
fi
if [ "$NATIVE" = 1 ]; then
    if [ "$ROLE" = master ]; then
        sudo -u ubuntu -H bash -euxo pipefail -c "
            mkdir -p ~/.ssh && chmod 700 ~/.ssh && ssh-keygen -q -t ed25519 -N '' -C $CLUSTER -f ~/.ssh/cluster
            aws s3 cp ~/.ssh/cluster.pub s3://$BUCKET/clusters/$CLUSTER/master.pub --only-show-errors"
    else
        sudo -u ubuntu -H bash -euxo pipefail -c "
            for i in \$(seq 1 120); do
                aws s3 cp s3://$BUCKET/clusters/$CLUSTER/master.pub /tmp/master.pub --only-show-errors && break; sleep 10
            done
            mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat /tmp/master.pub >> ~/.ssh/authorized_keys
            chmod 600 ~/.ssh/authorized_keys
            echo ready | aws s3 cp - s3://$BUCKET/clusters/$CLUSTER/workers/$MY_IP --only-show-errors"
    fi
fi

if [ "$ROLE" = master ]; then
    [ "$NATIVE" = 1 ] || systemd-run --unit spark-master "${ENV[@]}" \
        $SPARK_CLASS org.apache.spark.deploy.master.Master --host "$MY_IP" --port 7077 --webui-port 8080

    if [ -n "$AUTORUN" ]; then
        # Wait for the workers to register before benchmarking (aws_spark_bench.sh waits again per run).
        sleep 60
        sudo -u ubuntu -H bash -lc "cd ~/cse542-group15 && scripts/$SCRIPT $AUTORUN" || true
        shutdown -h +1
    fi
else
    PORT=7077
    if [ "$NATIVE" = 1 ]; then PORT=22; else systemd-run --unit spark-worker "${ENV[@]}" \
        $SPARK_CLASS org.apache.spark.deploy.worker.Worker "spark://$MASTER_IP:7077" \
        --host "$MY_IP" --cores "$WORKER_CORES" --memory "$WORKER_MEMORY"; fi

    # Watchdog: end this worker once the master has been gone for 10 minutes.
    cat > /usr/local/bin/spark-watchdog <<EOF
#!/bin/bash
misses=0
while sleep 60; do
    if timeout 5 bash -c "</dev/tcp/$MASTER_IP/$PORT" 2>/dev/null; then misses=0; else misses=\$((misses + 1)); fi
    if [ "\$misses" -ge 10 ]; then shutdown -h now; fi
done
EOF
    chmod +x /usr/local/bin/spark-watchdog
    systemd-run --unit spark-watchdog /usr/local/bin/spark-watchdog
fi
echo "spark node ready: role=$ROLE ip=$MY_IP master=$MASTER_IP"
