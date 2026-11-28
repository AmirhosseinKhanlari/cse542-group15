#!/usr/bin/env bash
# Measurement portion shared by the EC2 host wrapper and the local Linux rehearsal.
set -euo pipefail
if [[ $# != 5 || ! ( $1 == A || $1 == B ) ]]; then
    echo "usage: bash matrix.sh A|B PACKAGE PACKAGE_SHA256 BINARY_SHA256 RESULTS_DIR" >&2
    exit 2
fi
role=$1 pkg=$2 lock=$3 exe=$4 out=$5
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
arms=(Mt)
if [[ $role == A ]]; then arms=(C Ck); fi
for rep in warmup 1 2 3; do
    for batch in 200 1; do
        for k in 1 10; do
            for arm in "${arms[@]}"; do
                python3 experiments/aws-mantis-integration/epoch.py "$pkg" "$lock" "$exe" \
                    "$out/$arm-$k-$batch-$rep" --arm "$arm" --k "$k" --batch "$batch"
            done
        done
    done
done
