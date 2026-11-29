#!/usr/bin/env bash
set -euo pipefail
PROFILE=${AWS_PROFILE:-cse542}
REGION=us-east-2
RUN=${RUN_ID:-aws-mantis-ab-$(date -u +%Y%m%dT%H%M%SZ)}
AMI=ami-09cdee81def788c75
SUBNET=subnet-071a93578f3ef03ae
SG=sg-043ed1ba115c6fa1b
KEY=cse542-mantis-ab
MODE=${1:---dry-run}
case "$MODE" in --dry-run) args=(--dry-run);; --launch) args=();; *) exit 2;; esac
LEDGER=${RUN_LEDGER:-results/aws-mantis-live-$RUN}
mkdir -p "$LEDGER"
[ -r "$HOME/.ssh/id_ed25519.pub" ]
python3 - <<'PY' >/tmp/mantis-user-data
import json, os
pub=open(os.path.expanduser('~/.ssh/id_ed25519.pub')).read().strip()
timer='''[Unit]
Description=Mantis two-hour ceiling
[Timer]
OnBootSec=7200
Persistent=true
Unit=mantis-expiry.service
[Install]
WantedBy=timers.target
'''
service='''[Unit]
Description=Mantis terminate by guest poweroff
[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl poweroff
'''
cloud={"ssh_authorized_keys":[pub],"package_update":True,"packages":["docker.io","docker-buildx","jq","python3-pip","python3-numpy","python3-psutil","git","time","awscli"],"write_files":[{"path":"/etc/systemd/system/mantis-expiry.timer","permissions":"0644","content":timer},{"path":"/etc/systemd/system/mantis-expiry.service","permissions":"0644","content":service}],"runcmd":[["systemctl","daemon-reload"],["systemctl","enable","--now","docker"],["usermod","-aG","docker","ubuntu"],["systemctl","enable","--now","mantis-expiry.timer"]]}
print("#cloud-config")
print(json.dumps(cloud))
PY
aws --profile "$PROFILE" --region "$REGION" ec2 run-instances "${args[@]}" \
  --client-token "$RUN-native-2host" --count 2 --instance-type m7i-flex.large \
  --image-id "$AMI" --subnet-id "$SUBNET" --security-group-ids "$SG" --key-name "$KEY" \
  --metadata-options HttpTokens=required --enable-api-termination \
  --instance-initiated-shutdown-behavior terminate \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3,Iops=3000,Throughput=125,Encrypted=true,DeleteOnTermination=true}' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=RunId,Value=$RUN},{Key=Project,Value=cse542-mantis-ab}]" \
  --tag-specifications "ResourceType=volume,Tags=[{Key=RunId,Value=$RUN},{Key=Project,Value=cse542-mantis-ab}]" \
  --user-data file:///tmp/mantis-user-data --output json > "$LEDGER/launch.json"
if [[ $MODE == --launch ]]; then
  python3 - "$LEDGER/launch.json" "$LEDGER/instance-ids.txt" <<'PY'
import json,sys
items=json.load(open(sys.argv[1]))['Instances']
ids=[i['InstanceId'] for i in items]
if len(ids)!=2 or len(set(ids))!=2: raise SystemExit(f'Expected two new instances, got {ids}')
open(sys.argv[2],'w').write('\n'.join(ids)+'\n')
print('Recorded launch IDs:',*ids)
PY
fi
