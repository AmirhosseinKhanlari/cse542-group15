#!/usr/bin/env bash
# Guest runner for one single-instance Mantis benchmark. Invoked by mantis-user-data.sh.in after
# cloning the exact commit. It downloads pinned inputs and the approved linux/amd64 executable,
# runs the config-driven matrix, uploads evidence, and shuts the instance down.
#
# Environment (substituted by the launcher):
#   RUN_ID S3_URI COMMIT CONFIG_SHA EXPECTED_BINARY_SHA
#   DEADLINE_EPOCH GUEST_DEADLINE_EPOCH PROJECT_TAG KEEP_ALIVE
set -euxo pipefail
umask 077

: "${RUN_ID:?}" "${S3_URI:?}" "${COMMIT:?}" "${CONFIG_SHA:?}"
: "${DEADLINE_EPOCH:?}" "${GUEST_DEADLINE_EPOCH:?}" "${PROJECT_TAG:?}"
EXPECTED_BINARY_SHA=${EXPECTED_BINARY_SHA:-}
KEEP_ALIVE=${KEEP_ALIVE:-0}

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
RUN_DIR=${MANTIS_RUN_DIR:-/home/ubuntu/mantis-runs/$RUN_ID}
INPUT_DIR=${MANTIS_INPUT_DIR:-/home/ubuntu/mantis-inputs/$RUN_ID}
ARTIFACT_DIR=${MANTIS_ARTIFACT_DIR:-/home/ubuntu/mantis-artifacts/$RUN_ID}
LOG=/var/log/mantis-bench.log

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

finish() {
  status=$?
  trap - EXIT
  set +e
  if [[ ! -f $RUN_DIR/run.json ]]; then
    mkdir -p "$RUN_DIR"
    printf '{"schema_version":1,"run_id":"%s","status":"failed","error":"guest runner exited with status %s","source_commit":"%s"}\n' \
      "$RUN_ID" "$status" "$COMMIT" > "$RUN_DIR/run.json"
  fi
  if [[ $status != 0 ]]; then aws s3 cp "$RUN_DIR/run.json" "$S3_URI/guest-failure.json" --only-show-errors; fi
  if [[ -f $LOG ]]; then
    aws s3 cp "$LOG" "$S3_URI/logs/guest.log" --only-show-errors
  fi
  if [[ $KEEP_ALIVE != 1 ]]; then
    /sbin/shutdown -h now "Mantis benchmark finished"
  fi
  exit "$status"
}
trap finish EXIT

test "$(git rev-parse HEAD)" = "$COMMIT"
test -z "$(git status --porcelain)"
mkdir -p "$INPUT_DIR" "$ARTIFACT_DIR"
test ! -e "$RUN_DIR"

aws s3 cp "$S3_URI/config.yaml" "$INPUT_DIR/config.yaml" --only-show-errors
[[ $(sha256 "$INPUT_DIR/config.yaml") == "$CONFIG_SHA" ]] || {
  echo "FAIL: downloaded config does not match the launcher's config pin" >&2
  exit 74
}
aws s3 cp "$S3_URI/inputs/SHA256SUMS" "$INPUT_DIR/SHA256SUMS" --only-show-errors
aws s3 sync "$S3_URI/inputs" "$INPUT_DIR" --exclude SHA256SUMS --only-show-errors
echo "$INPUT_SHA  $INPUT_DIR/SHA256SUMS" | sha256sum -c -
(cd "$INPUT_DIR" && sha256sum -c SHA256SUMS)

aws s3 cp "$S3_URI/artifact/build.json" "$ARTIFACT_DIR/build.json" --only-show-errors
test "$(sha256 "$ARTIFACT_DIR/build.json")" = "$BUILD_SHA"
python3 -m venv "$INPUT_DIR/venv"
(cd "$ROOT" && . scripts/lib/uv_pins.sh && uv_locked_pins "$INPUT_DIR/pins-core.txt")   # locked core (uv.lock)
"$INPUT_DIR/venv/bin/pip" install -r "$INPUT_DIR/pins-core.txt"
read -r KIND BIN MEM < <("$INPUT_DIR/venv/bin/python" -c '
import yaml, sys
c = yaml.safe_load(open(sys.argv[1]))
b = c["benchmark"]
print(b.get("kind", "hst1"), c["build"].get("binary", "flow_distributed"), int(b.get("memory_max_mib", 0)))' "$INPUT_DIR/config.yaml")
aws s3 cp "$S3_URI/artifact/$BIN" "$ARTIFACT_DIR/$BIN" --only-show-errors
test "$(sha256 "$ARTIFACT_DIR/$BIN")" = "$EXPECTED_BINARY_SHA"
readelf -h "$ARTIFACT_DIR/$BIN" | grep 'Machine:.*X86-64'
chmod 755 "$ARTIFACT_DIR/$BIN"
if [[ $KIND == scalability ]]; then
  # Retrieval scalability: inputs are published dataset recipes (fetched and SHA-checked by the runner); every
  # arm phase gets its own transient cgroup with MemoryMax and no swap (systemd-run --scope inside the runner).
  (cd "$ROOT" && . scripts/lib/uv_pins.sh && uv_locked_pins "$INPUT_DIR/pins-retrieval.txt" --only-group retrieval-harness)
  "$INPUT_DIR/venv/bin/pip" install -r "$INPUT_DIR/pins-retrieval.txt"
  # Optional diagnostics only: the runner probes which counters exist and skips perf cells without them.
  DEBIAN_FRONTEND=noninteractive apt-get install -y linux-tools-common "linux-tools-$(uname -r)" \
    || echo "perf is unavailable; diagnostic perf cells will be recorded as skipped"
  "$INPUT_DIR/venv/bin/python" "$ROOT/experiments/cesnet-tls22/shared/scal_guest.py" \
    --config "$INPUT_DIR/config.yaml" \
    --binary "$ARTIFACT_DIR/$BIN" \
    --work "/home/ubuntu/mantis-work/$RUN_ID" \
    --out "$RUN_DIR" \
    --run-id "$RUN_ID" \
    --deadline-epoch "$DEADLINE_EPOCH" \
    --s3-uri "$S3_URI/output" \
    --expected-commit "$COMMIT" \
    --expected-binary-sha "$EXPECTED_BINARY_SHA"
  exit 0
fi
systemd-run --wait --pipe --collect --working-directory="$ROOT" \
  --setenv="AWS_REGION=$AWS_REGION" \
  -p MemoryAccounting=yes -p "MemoryMax=${MEM}M" -p MemorySwapMax=0 \
  "$INPUT_DIR/venv/bin/python" "$ROOT/experiments/aws-mantis-integration/bench.py" \
  --config "$INPUT_DIR/config.yaml" \
  --source-root "$ROOT" \
  --out "$RUN_DIR" \
  --package-dir "A=$INPUT_DIR/pkg-A" \
  --package-dir "B=$INPUT_DIR/pkg-B" \
  --binary "$ARTIFACT_DIR/$BIN" \
  --build-manifest "$ARTIFACT_DIR/build.json" \
  --run-id "$RUN_ID" \
  --deadline-epoch "$DEADLINE_EPOCH" \
  --s3-uri "$S3_URI/output" \
  --expected-commit "$COMMIT" \
  --expected-binary-sha "$EXPECTED_BINARY_SHA"
