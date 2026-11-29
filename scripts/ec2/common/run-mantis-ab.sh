#!/usr/bin/env bash
set -euo pipefail
# Runtime backend selector. No backend is baked into the image.
# Usage:
#   run-mantis-ab.sh --single C|Ck|Mt IMAGE SOURCE_ROOT OUT [A|B|both]
#   run-mantis-ab.sh --ab-role A|B IMAGE SOURCE_ROOT OUT
MODE=${1:?expected --single or --ab-role}
shift
case "$MODE" in
  --single)
    [[ $# -ge 4 ]] || { echo 'single mode needs BACKEND IMAGE SOURCE_ROOT OUT [FEATURE_SET]' >&2; exit 2; }
    BACKENDS=$1; IMAGE=$2; SOURCE=$3; OUT=$4; FEATURE_SET=${5:-both}; shift 4; [[ $# -gt 0 ]] && shift
    ;;
  --ab-role)
    [[ $# == 4 ]] || { echo 'A/B role needs A|B IMAGE SOURCE_ROOT OUT' >&2; exit 2; }
    ROLE=$1; IMAGE=$2; SOURCE=$3; OUT=$4
    FEATURE_SET=both
    ;;
  *) echo 'expected --single or --ab-role' >&2; exit 2 ;;
esac
CONFIG=${CONFIG:-$SOURCE/repo/configs/mantis-aws-ab.yaml}
if [[ $MODE == --ab-role ]]; then
  BACKENDS=$(python3 - "$CONFIG" "$ROLE" <<'PY'
import sys, yaml
cfg=yaml.safe_load(open(sys.argv[1]))
key='host_a_backends' if sys.argv[2]=='A' else 'host_b_backends'
print(' '.join(cfg['selection'][key]))
PY
)
else
  python3 - "$CONFIG" "$BACKENDS" <<'PY'
import sys, yaml
allowed=yaml.safe_load(open(sys.argv[1]))['selection']['supported_backends']
for b in sys.argv[2].split(','):
    if b not in allowed: raise SystemExit(f'unsupported backend {b}; supported: {allowed}')
PY
  BACKENDS=${BACKENDS//,/ }
fi

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo 'FAIL: host is not Linux/x86-64' >&2; exit 70; }
mkdir -p "$OUT"
PLATFORM=$(docker image inspect "$IMAGE" --format '{{.Os}}/{{.Architecture}}')
[[ $PLATFORM == linux/amd64 ]] || { echo "FAIL: image is $PLATFORM" >&2; exit 72; }
BINARY=/src/rust/flow_index/target/release/flow_distributed
docker run --rm --platform linux/amd64 --entrypoint readelf "$IMAGE" -h "$BINARY" > "$OUT/docker-readelf.txt"
grep -q 'Machine:.*X86-64' "$OUT/docker-readelf.txt"
BIN_SHA=$(docker run --rm --platform linux/amd64 --entrypoint sha256sum "$IMAGE" "$BINARY" | awk '{print $1}')
[[ ${#BIN_SHA} == 64 ]]
docker run --rm --platform linux/amd64 --entrypoint sh "$IMAGE" -ec 'cat /src/rust/flow_index/target/release/flow_distributed' > "$OUT/flow_distributed"
chmod 755 "$OUT/flow_distributed"
test "$(sha256sum "$OUT/flow_distributed" | awk '{print $1}')" = "$BIN_SHA"
export FLOW_DISTRIBUTED_BIN="$OUT/flow_distributed"
export PYTHONPATH="$SOURCE/repo${PYTHONPATH:+:$PYTHONPATH}"
cp "$CONFIG" "$OUT/config.yaml"

read -r K_VALUES BATCH_VALUES REPS WARMUPS WORKERS < <(python3 - "$CONFIG" <<'PY'
import sys, yaml
b=yaml.safe_load(open(sys.argv[1]))['benchmark']
print(','.join(map(str,b['k_values'])), ','.join(map(str,b['batches'])), b['reps'], b['warmup_reps'], b['initial_worker_count'])
PY
)
[[ $WORKERS == 1 ]] || { echo 'FAIL: current single-host benchmark harness requires one worker; multi-worker harness is future work' >&2; exit 79; }
for ARM in $BACKENDS; do
  case "$ARM" in C|Ck|Mt) ;; Mr) echo 'Mr (RRR) is documented but unsupported' >&2; exit 78;; *) echo "unsupported backend $ARM" >&2; exit 78;; esac
  for FS in A B; do
    [[ $FEATURE_SET == both || $FEATURE_SET == "$FS" ]] || continue
    PKG="$SOURCE/aws-pkg-$FS"
    [[ -f "$PKG/package.json" ]] || { echo "FAIL: missing $PKG/package.json" >&2; exit 74; }
    PIN=$(sha256sum "$PKG/package.json" | awk '{print $1}')
    EXPECTED_PIN=$(python3 - "$CONFIG" "$FS" <<'PY'
import sys, yaml
cfg=yaml.safe_load(open(sys.argv[1]))
print(cfg['packages'][sys.argv[2]+'_sha256'])
PY
)
    [[ $PIN == "$EXPECTED_PIN" ]] || { echo "FAIL: package $FS hash $PIN != approved $EXPECTED_PIN" >&2; exit 74; }
    for K in ${K_VALUES//,/ }; do
      for BATCH in ${BATCH_VALUES//,/ }; do
        for REP in $(seq 1 "$WARMUPS"); do
          python3 "$SOURCE/repo/experiments/aws-mantis-integration/epoch.py" "$PKG" "$PIN" "$BIN_SHA" \
            "$OUT/$ARM-$FS-k$K-b$BATCH-warmup$REP" --arm "$ARM" --k "$K" --batch "$BATCH"
        done
        for REP in $(seq 1 "$REPS"); do
          python3 "$SOURCE/repo/experiments/aws-mantis-integration/epoch.py" "$PKG" "$PIN" "$BIN_SHA" \
            "$OUT/$ARM-$FS-k$K-b$BATCH-r$REP" --arm "$ARM" --k "$K" --batch "$BATCH"
        done
      done
    done
  done
done
