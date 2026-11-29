#!/usr/bin/env bash
# This script intentionally refuses ARM Macs. Build the production image on native EC2 x86-64 instead.
set -euo pipefail
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo 'Refusing cross-architecture build: run scripts/ec2/build/build-and-verify.sh on EC2 B (native x86-64).' >&2
  exit 70
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-"$ROOT/artifacts/flow_distributed-linux-amd64"}
mkdir -p "$(dirname "$OUT")"
test "$(rustc --version)" = 'rustc 1.100.0 (0ef1bc386 2026-11-09)'
RUSTFLAGS='-C target-cpu=x86-64-v3' cargo build --locked --release \
  --manifest-path "$ROOT/rust/flow_index/Cargo.toml" --bin flow_distributed
cp "$ROOT/rust/flow_index/target/release/flow_distributed" "$OUT"
chmod 755 "$OUT"
file "$OUT"
readelf -h "$OUT" | grep 'Machine:.*X86-64'
sha256sum "$OUT"
