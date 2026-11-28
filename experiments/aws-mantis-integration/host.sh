#!/usr/bin/env bash
# On one owner-assigned EC2 host, from the verified checkout. No provisioning or transfers.
set -euo pipefail
if [[ $# != 5 || ! ( $1 == A || $1 == B ) ]]; then
    echo "usage: bash host.sh A|B PACKAGE PACKAGE_SHA256 BINARY_SHA256 NEW_RESULTS" >&2
    exit 2
fi
role=$1 pkg=$(realpath "$2") lock=$3 exe=$4
mkdir "$5"
out=$(realpath "$5")
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD
export LC_ALL=C
[[ $(uname -m) == x86_64 && -x /usr/bin/time ]]
git diff --quiet HEAD
git rev-parse HEAD > "$out/commit"
md=http://169.254.169.254/latest
token=$(curl --noproxy '*' -fsS --max-time 3 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' "$md/api/token")
curl --noproxy '*' -fsS --max-time 3 -H "X-aws-ec2-metadata-token: $token" \
    "$md/dynamic/instance-identity/document" > "$out/instance.json"
lscpu > "$out/lscpu.txt"
taskset -pc $$ > "$out/affinity.txt"
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT > "$out/storage.txt"
findmnt -T "$pkg" >> "$out/storage.txt"
uname -sr > "$out/kernel"
exec bash experiments/aws-mantis-integration/matrix.sh "$role" "$pkg" "$lock" "$exe" "$out"
