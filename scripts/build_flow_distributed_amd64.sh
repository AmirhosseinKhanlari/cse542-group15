#!/usr/bin/env bash
# Native AMD64 build or explicit fail. This script does not assume Apple M2 can emit Linux x86.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-"$ROOT/artifacts/flow_distributed-linux-amd64"}

if [[ $(uname -m) == x86_64 ]] && [[ $(uname -s) == Linux ]]; then
  test "$(rustc --version | cut -d' ' -f2)" = 1.100.0
  mkdir -p "$(dirname "$OUT")"
  RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --locked --release \
    --manifest-path rust/flow_index/Cargo.toml --bin flow_distributed
  cp rust/flow_index/target/release/flow_distributed "$OUT"
else
  docker pull --platform linux/amd64 rust:1.100.0-bookworm >/dev/null
  docker run --rm --platform linux/amd64 -v "$ROOT:/src:rw" -w /src \
    rust:1.100.0-bookworm bash -ec '
      test "$(uname -m)" = x86_64
      test "$(rustc --version)" = "rustc 1.100.0 (0ef1bc386 2026-11-09)"
      RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --locked --release \
        --manifest-path rust/flow_index/Cargo.toml --bin flow_distributed
      cp rust/flow_index/target/release/flow_distributed /src/.flow_distributed-amd64
    '
  mkdir -p "$(dirname "$OUT")"
  cp "$ROOT/.flow_distributed-amd64" "$OUT"
  rm -f "$ROOT/.flow_distributed-amd64"
fi
chmod 755 "$OUT"
file "$OUT"
readelf -h "$OUT" | grep -E "Class:|Data:|Machine:"
readelf -h "$OUT" | grep -q 'Machine:.*Advanced Micro Devices X86-64'
sha256sum "$OUT"
