#!/usr/bin/env bash
set -euo pipefail
# Run once on EC2 B, the native m7i-flex.large Linux/x86-64 build host.
ROOT=${1:?usage: build-and-verify.sh SOURCE_ROOT}
OUT=${2:-/home/ubuntu/mantis-ab/artifacts}
COMMIT=d72e6a4
mkdir -p "$OUT"

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo 'FAIL: build host is not Linux/x86-64' >&2
  exit 70
fi
cd "$ROOT"
if [[ $(git rev-parse HEAD) != $(git rev-parse "$COMMIT"^{}) ]]; then
  echo "FAIL: source commit is $(git rev-parse HEAD), not $COMMIT" >&2
  exit 71
fi
if [[ -n $(git status --porcelain) ]]; then
  echo 'FAIL: source snapshot is dirty' >&2
  exit 71
fi

docker build --platform linux/amd64 -f Dockerfile.mantis-amd64 \
  -t cse542/flow-distributed:d72e6a4-linux-amd64 .

IMAGE=cse542/flow-distributed:d72e6a4-linux-amd64
IMAGE_ID=$(docker image inspect "$IMAGE" --format '{{.Id}}')
PLATFORM=$(docker image inspect "$IMAGE" --format '{{.Os}}/{{.Architecture}}')
[[ $PLATFORM == linux/amd64 ]] || { echo "FAIL: image is $PLATFORM" >&2; exit 72; }

docker run --rm --platform linux/amd64 --entrypoint sh "$IMAGE" -ec '
  test "$(uname -m)" = x86_64
  file /src/rust/flow_index/target/release/flow_distributed
  readelf -h /src/rust/flow_index/target/release/flow_distributed | grep "Machine:.*X86-64"
  sha256sum /src/rust/flow_index/target/release/flow_distributed
' | tee "$OUT/executable.txt"

BIN_SHA=$(docker run --rm --platform linux/amd64 --entrypoint sha256sum "$IMAGE" /src/rust/flow_index/target/release/flow_distributed | awk '{print $1}')
[[ ${#BIN_SHA} == 64 ]] || exit 72

docker run --rm --platform linux/amd64 --entrypoint /src/rust/flow_index/target/release/flow_distributed "$IMAGE" direct --help >/dev/null

docker save "$IMAGE" -o "$OUT/flow-distributed-d72e6a4-linux-amd64.tar"
ARCHIVE_SHA=$(sha256sum "$OUT/flow-distributed-d72e6a4-linux-amd64.tar" | awk '{print $1}')
{
  FULL_COMMIT=$(git rev-parse HEAD)
  echo "commit $FULL_COMMIT"
  echo "toolchain rustc-1.100.0-0ef1bc386"
  echo "docker_platform linux/amd64"
  echo "docker_image_id $IMAGE_ID"
  echo "docker_image_platform $PLATFORM"
  echo "executable_sha256 $BIN_SHA"
  echo "archive_sha256 $ARCHIVE_SHA"
} > "$OUT/manifest.txt"
sha256sum "$OUT/flow-distributed-d72e6a4-linux-amd64.tar" "$OUT/manifest.txt"
cat "$OUT/manifest.txt"
