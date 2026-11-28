"""Application-level historical similarity for offline Android adware classification (Phase 0 / Phase 1).

Plan and frozen protocol: docs/plans/offline-historical-similarity.md. Modules:

* data       - guarded loading of app groups (flow IDs = row positions in flows_sorted.parquet)
* folds      - package-grouped, class-stratified outer/inner folds and pilot query sampling
* reference  - fold-local quantization, exact (app, vector) dedup, deterministic per-app cap
* similarity - exact per-app maxima: NumPy oracle (missing-aware) and the Rust plain / RRR backends
* lift       - support counts, app-level lift, global control, label permutation
* combine    - fixed-spline L2 logistic combiners (Models 0/1/2) and inner-only tau selection
* metrics    - weighted flow metrics, app-level metrics, app-cluster bootstrap, threshold control
* rf         - baseline and app-weighted Random Forests
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 20261128
GIB = 2 ** 30


def guard(need_gib=0.5, reserve_gib=4.0, wait_seconds=600, poll=10):
    """The repository's admission rule (`experiments/benchmark_flow_retrieval.guard`): keep a 4 GiB host reserve
    plus this stage's own estimate available; the repository's 4.50 GiB figure is that reserve plus one 512 MiB
    retrieval process. Waits up to `wait_seconds` for memory (other processes fluctuate), then refuses."""
    import time
    import psutil
    if os.environ.get('CSE542_ALLOW_FINAL_TEST'):
        raise ValueError('CSE542_ALLOW_FINAL_TEST must not be set for this experiment')
    deadline = time.monotonic() + wait_seconds
    while True:
        available = psutil.virtual_memory().available
        if available >= (reserve_gib + need_gib) * GIB:
            return available
        if time.monotonic() >= deadline:
            raise RuntimeError(f'not admitted: {available / GIB:.2f} GiB available, '
                               f'need {reserve_gib + need_gib:.2f} GiB')
        time.sleep(poll)
