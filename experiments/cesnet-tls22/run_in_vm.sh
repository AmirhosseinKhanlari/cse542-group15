#!/bin/sh
# Run one CESNET-TLS22 stage as a fresh process in a fresh container in the existing Colima Linux VM.
#
#   experiments/cesnet-tls22/run_in_vm.sh experiments.cesnet_tls22_prepare inspect ...
#
# One container per stage, so the cgroup memory.peak is that stage's peak. The memory cap is a hard
# limit with swap disabled (default 3 GiB, CESNET_TLS22_MEMORY overrides). The repository is mounted
# read-only; data, staged outputs and the Linux venv live outside the repository under CESNET_TLS22_ROOT
# (default ~/data/cesnet-tls22), mounted at the same path so manifests record host-valid paths.
# Numeric and blosc thread pools are limited to one thread.
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${CESNET_TLS22_ROOT:-$HOME/data/cesnet-tls22}
MEM=${CESNET_TLS22_MEMORY:-3g}
IMAGE=${CESNET_TLS22_IMAGE:-python:3.12-slim-bookworm}
exec docker run --rm --memory "$MEM" --memory-swap "$MEM" \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 \
  -e VECLIB_MAXIMUM_THREADS=1 -e BLOSC_NTHREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e CESNET_TLS22_ROOT="$DATA" -e CESNET_TLS22_IMAGE="$IMAGE" \
  -v "$REPO":/repo:ro -v "$DATA":"$DATA" -v "$DATA/env":/env:ro -w /repo \
  "$IMAGE" /env/linux-py312/bin/python -m "$@"
