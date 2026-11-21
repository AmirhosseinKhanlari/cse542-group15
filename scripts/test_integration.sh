#!/usr/bin/env bash
# Integration test on a slice of the real data (about 1 minute; needs the local dataset and base model).
# Uncached, cold-cache and warm-cache runs must give identical results, the warm run must load and
# fit nothing, and the final-test guard must still refuse reserved captures.
set -euo pipefail
cd "$(dirname "$0")/.."

CSE542_INTEGRATION=1 python3 -m unittest -v tests.test_real_data_cache
