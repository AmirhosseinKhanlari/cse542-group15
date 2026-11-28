#!/usr/bin/env bash
set -euo pipefail
# One host role per invocation. Ck-vs-Mt is primary; C-vs-Mt is a separate deployment baseline.
ROLE=${1:?A for C/Ck or B for Mt}
IMAGE=${2:?Docker image ID or tag}
SOURCE=${3:?staged source/package root}
OUT=${4:?new result directory}
CONFIG=${5:-configs/mantis-aws-ab.yaml}

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'FAIL: host is not Linux/x86-64' >&2; exit 70; }
mkdir -p "$OUT"
PLATFORM=$(docker image inspect "$IMAGE" --format '{{.Os}}/{{.Architecture}}')
[[ $PLATFORM == linux/amd64 ]] || { echo "FAIL: image is $PLATFORM" >&2; exit 72; }

BINARY=/src/rust/flow_index/target/release/flow_distributed
docker run --rm --platform linux/amd64 --entrypoint file "$IMAGE" "$BINARY" | tee "$OUT/docker-file.txt"
docker run --rm --platform linux/amd64 --entrypoint readelf "$IMAGE" -h "$BINARY" | tee "$OUT/docker-readelf.txt"
grep -q 'Machine:.*X86-64' "$OUT/docker-readelf.txt"
BIN_SHA=$(docker run --rm --platform linux/amd64 --entrypoint sha256sum "$IMAGE" "$BINARY" | awk '{print $1}')
[[ ${#BIN_SHA} == 64 ]]
mkdir -p "$OUT/bin"
docker run --rm --platform linux/amd64 --entrypoint sh "$IMAGE" -ec 'cat /src/rust/flow_index/target/release/flow_distributed' > "$OUT/bin/flow_distributed"
chmod 755 "$OUT/bin/flow_distributed"
test "$(sha256sum "$OUT/bin/flow_distributed" | awk '{print $1}')" = "$BIN_SHA"
cp "$CONFIG" "$OUT/config.yaml"

docker run --rm --platform linux/amd64 --entrypoint /src/rust/flow_index/target/release/flow_distributed "$IMAGE" direct --help >/dev/null

export FLOW_DISTRIBUTED_BIN="$OUT/bin/flow_distributed"
case "$ROLE" in
  A) arms=(C Ck) ;;
  B) arms=(Mt) ;;
  *) echo 'FAIL: ROLE must be A or B' >&2; exit 73 ;;
esac

python3 - <<'PY'
import sys
print('PYTHON_OK')
PY

if [[ ! -f "$SOURCE/experiments/aws-mantis-integration/epoch.py" ]]; then echo "FAIL: source snapshot lacks epoch.py" >&2; exit 74; fi
for ARM in "${arms[@]}"; do
  for FS in A B; do
    PKG="$SOURCE/aws-pkg-$FS"
    [[ -f "$PKG/package.json" ]] || { echo "FAIL: missing $PKG/package.json" >&2; exit 74; }
    PIN=$(sha256sum "$PKG/package.json" | awk '{print $1}')
    python3 "$SOURCE/experiments/aws-mantis-integration/epoch.py" "$PKG" "$PIN" "$BIN_SHA" \
      "$OUT/$ARM-$FS" --arm "$ARM" --k 10 --batch 200
  done
done
