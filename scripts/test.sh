#!/usr/bin/env bash
# Fast checks before every commit (about 30 s, no real data needed):
# the unit tests, including the replay regression fixture, then the teammate's detector tests.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m unittest discover -s tests
python3 drift_detection/test_drift_psi.py
