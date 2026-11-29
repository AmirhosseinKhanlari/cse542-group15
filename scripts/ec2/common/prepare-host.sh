#!/usr/bin/env bash
set -euo pipefail
# Shared by both EC2 hosts. Root required only for Docker/package setup.
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo "FAIL: EC2 host architecture must be Linux/x86_64, got $(uname -s)/$(uname -m)" >&2
  exit 70
fi
sudo apt-get update -qq
DEBIAN_FRONTEND=noninteractive sudo apt-get install -y docker.io docker-buildx jq git python3-pip python3-numpy python3-psutil python3-yaml awscli time file binutils
sudo systemctl enable --now docker
sudo usermod -aG docker ubuntu

docker info --format '{{.Architecture}}'
test "$(docker info --format '{{.Architecture}}')" = x86_64

grep -q '^PRETTY_NAME="Ubuntu 24\.04\.[0-9]* LTS"$' /etc/os-release
cat >/tmp/mantis-expiry.timer <<'EOF'
[Unit]
Description=Mantis AWS A/B two-hour ceiling
[Timer]
OnBootSec=7200
Persistent=true
Unit=mantis-expiry.service
[Install]
WantedBy=timers.target
EOF
cat >/tmp/mantis-expiry.service <<'EOF'
[Unit]
Description=Mantis guest poweroff at the two-hour ceiling
[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl poweroff
EOF
sudo install -m 0644 /tmp/mantis-expiry.timer /etc/systemd/system/mantis-expiry.timer
sudo install -m 0644 /tmp/mantis-expiry.service /etc/systemd/system/mantis-expiry.service
sudo systemctl daemon-reload
sudo systemctl enable --now mantis-expiry.timer
sudo systemctl is-active mantis-expiry.timer
systemctl show mantis-expiry.timer -p NextElapseUSecRealtime --value
