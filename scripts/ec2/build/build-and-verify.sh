#!/usr/bin/env bash
# Build the pinned linux/amd64 executable, verify it, and write the build manifest consumed by bench.py.
#
# Usage:
#   build-and-verify.sh SOURCE_ROOT OUT [--local] [--allow-dirty] [--archive]
#
# On EC2 this runs as root on Ubuntu 24.04/x86-64. --local permits a macOS/Linux Docker host
# for an image-build rehearsal; it still refuses to claim a clean source tree unless it is clean.
set -euo pipefail

ROOT=${1:?usage: build-and-verify.sh SOURCE_ROOT OUT [--local] [--allow-dirty] [--archive]}
OUT=${2:?usage: build-and-verify.sh SOURCE_ROOT OUT [--local] [--allow-dirty] [--archive]}
shift 2
LOCAL=0
ALLOW_DIRTY=0
KEEP_ARCHIVE=0
while (($#)); do
  case "$1" in
    --local) LOCAL=1 ;;
    --allow-dirty) ALLOW_DIRTY=1 ;;
    --archive) KEEP_ARCHIVE=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if ! git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null; then
  echo "FAIL: $ROOT is not a Git checkout" >&2
  exit 71
fi
cd "$ROOT"
CONFIG=${MANTIS_CONFIG:-$ROOT/configs/mantis-aws-ab.yaml}
case $CONFIG in /*) ;; *) CONFIG=$ROOT/$CONFIG ;; esac
[[ -f $CONFIG ]] || { echo "FAIL: missing $CONFIG" >&2; exit 71; }

# Each value is a line (the compiler version contains spaces). Compatible with Bash 3.
{
  read -r PLATFORM
  read -r DOCKERFILE
  read -r TOOLCHAIN
  read -r RUSTFLAGS
  read -r BASE_IMAGE
  read -r BIN
} < <(python3 - "$CONFIG" <<'PYTHON'
import sys, yaml
build = yaml.safe_load(open(sys.argv[1]))['build']
for key in ('platform', 'dockerfile', 'toolchain', 'rustflags', 'base_image'):
    print(build[key])
print(build.get('binary', 'flow_distributed'))
PYTHON
)
[[ $BIN == flow_distributed || $BIN == mantis_bench ]] || { echo "FAIL: build.binary must be flow_distributed or mantis_bench" >&2; exit 72; }
[[ $PLATFORM == linux/amd64 ]] || { echo "FAIL: build.platform must be linux/amd64" >&2; exit 72; }
[[ -f $DOCKERFILE ]] || { echo "FAIL: missing Dockerfile $DOCKERFILE" >&2; exit 71; }
grep -Fxq "FROM --platform=$PLATFORM $BASE_IMAGE" "$DOCKERFILE" || {
  echo "FAIL: Dockerfile base image does not match build.base_image ($BASE_IMAGE)" >&2
  exit 72
}

if [[ $LOCAL == 0 ]]; then
  [[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
    echo "FAIL: build host must be Linux/x86-64; use --local for a Docker-only rehearsal" >&2
    exit 70
  }
fi
command -v docker >/dev/null || { echo 'FAIL: docker is required' >&2; exit 72; }

BUILD_COMMIT=$(git rev-parse HEAD)
DIRTY=0
if [[ -n $(git status --porcelain) ]]; then
  DIRTY=1
  if [[ $ALLOW_DIRTY == 0 ]]; then
    echo 'FAIL: source snapshot is dirty; commit the reviewed implementation first' >&2
    exit 71
  fi
fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
CONFIG_SHA=$(python3 - "$CONFIG" <<'PY'
import hashlib, sys
print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())
PY
)
DOCKERFILE_SHA=$(python3 - "$DOCKERFILE" <<'PY'
import hashlib, sys
print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())
PY
)

IMAGE="cse542/${BIN//_/-}:${BUILD_COMMIT:0:12}-linux-amd64"
echo "Building $IMAGE from $BUILD_COMMIT (platform $PLATFORM)"
docker build --platform "$PLATFORM" -f "$DOCKERFILE" -t "$IMAGE" .
IMAGE_ID=$(docker image inspect "$IMAGE" --format '{{.Id}}')
IMAGE_PLATFORM=$(docker image inspect "$IMAGE" --format '{{.Os}}/{{.Architecture}}')
[[ $IMAGE_PLATFORM == "$PLATFORM" ]] || { echo "FAIL: image platform $IMAGE_PLATFORM != $PLATFORM" >&2; exit 72; }

RUSTC=$(docker run --rm --platform "$PLATFORM" --entrypoint rustc "$IMAGE" --version)
test "$(docker run --rm --platform "$PLATFORM" --entrypoint printenv "$IMAGE" RUSTFLAGS)" = "$RUSTFLAGS"
[[ $RUSTC == "$TOOLCHAIN" ]] || {
  echo "FAIL: image rustc '$RUSTC' != configured '$TOOLCHAIN'" >&2
  exit 72
}
# BIN is passed into the container: the script is single-quoted, so $BIN expands there (it was empty before, which
# checked the directory instead of the executable when build.binary is mantis_bench).
docker run --rm --platform "$PLATFORM" -e BIN="$BIN" --entrypoint sh "$IMAGE" -ec '
  test -n "$BIN"
  test "$(uname -m)" = x86_64
  file /src/rust/flow_index/target/release/$BIN
  readelf -h /src/rust/flow_index/target/release/$BIN | grep "Machine:.*X86-64"
' | tee "$OUT/executable.txt"

CONTAINER_SHA=$(docker run --rm --platform "$PLATFORM" --entrypoint sha256sum "$IMAGE" \
  /src/rust/flow_index/target/release/$BIN | awk '{print $1}')
[[ ${#CONTAINER_SHA} == 64 ]] || { echo 'FAIL: could not hash the image executable' >&2; exit 72; }

CID=$(docker create --platform "$PLATFORM" "$IMAGE")
cleanup() {
  docker rm -f "$CID" >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker cp "$CID:/src/rust/flow_index/target/release/$BIN" "$OUT/$BIN"
chmod 755 "$OUT/$BIN"
HOST_SHA=$(python3 - "$OUT/$BIN" <<'PY'
import hashlib, sys
print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())
PY
)
[[ $HOST_SHA == "$CONTAINER_SHA" ]] || {
  echo "FAIL: extracted binary $HOST_SHA != image binary $CONTAINER_SHA" >&2
  exit 72
}

# Start-up self-check (the x86-64-v3 executable runs on this platform). flow_distributed accepts --help;
# mantis_bench has no --help and exits non-zero after printing "usage: mantis_bench ...", which equally proves it ran.
selfcheck() {
  local out status=0
  out=$("$@" --help 2>&1) || status=$?
  [[ $status == 0 ]] || grep -q "usage: $BIN" <<<"$out" || {
    echo "FAIL: $BIN self-check (exit $status): ${out:0:300}" >&2
    exit 72
  }
}
if [[ $LOCAL == 0 ]]; then
  selfcheck "$OUT/$BIN"
elif [[ -n ${MANTIS_LOCAL_BINFMT:-} ]]; then
  # tonistiigi's binfmt build preserves argv[0]; supply the executable and argv[0].
  selfcheck docker run --rm --init --platform "$PLATFORM" -v "$MANTIS_LOCAL_BINFMT:/emulator:ro" \
    --entrypoint /emulator "$IMAGE" /src/rust/flow_index/target/release/$BIN $BIN
else
  selfcheck docker run --rm --init --platform "$PLATFORM" --entrypoint /src/rust/flow_index/target/release/$BIN \
    "$IMAGE"
fi

ARCHIVE_SHA=
if [[ $KEEP_ARCHIVE == 1 ]]; then
  ARCHIVE=$OUT/${BIN//_/-}-linux-amd64.tar
  docker save "$IMAGE" -o "$ARCHIVE"
  ARCHIVE_SHA=$(python3 - "$ARCHIVE" <<'PY'
import hashlib, sys
print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())
PY
  )
fi

export ROOT OUT IMAGE IMAGE_ID IMAGE_PLATFORM BUILD_COMMIT DIRTY CONFIG_SHA DOCKERFILE_SHA
export TOOLCHAIN RUSTFLAGS BASE_IMAGE HOST_SHA ARCHIVE_SHA BIN
python3 - "$OUT/build.json" <<'PY'
import datetime, json, os, platform, sys
clean = os.environ['DIRTY'] == '0'
manifest = {
    'schema_version': 1,
    'deployment_commit': os.environ['BUILD_COMMIT'],
    'source_clean': clean,
    'source_root': os.environ['ROOT'],
    'config_sha256': os.environ['CONFIG_SHA'],
    'dockerfile_sha256': os.environ['DOCKERFILE_SHA'],
    'docker_platform': os.environ['IMAGE_PLATFORM'],
    'docker_image': os.environ['IMAGE'],
    'docker_image_id': os.environ['IMAGE_ID'],
    'base_image': os.environ['BASE_IMAGE'],
    'rustc_version': os.environ['TOOLCHAIN'],
    'rustflags': os.environ['RUSTFLAGS'],
    'executable': os.environ['BIN'],
    'executable_sha256': os.environ['HOST_SHA'],
    'executable_bytes': os.path.getsize(os.path.join(os.environ['OUT'], os.environ['BIN'])),
    'archive_sha256': os.environ['ARCHIVE_SHA'] or None,
    'built_at_utc': datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
    'build_host': platform.platform(),
}
with open(sys.argv[1], 'x') as handle:
    json.dump(manifest, handle, indent=2, sort_keys=True)
    handle.write('\n')
print(json.dumps(manifest, indent=2, sort_keys=True))
PY
echo "PASS: $HOST_SHA  $OUT/$BIN"
