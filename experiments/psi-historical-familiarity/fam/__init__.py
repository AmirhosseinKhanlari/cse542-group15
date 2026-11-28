"""Historical kNN familiarity versus PSI on CESNET-TLS22 (protocol: ../PLAN.md, section 10).

Modules:

* familiarity - exact d1 from `mantis_bench appmax` (one app spanning the reference), radius and no-valid
  statuses, the NumPy oracle, length bands, thresholds and batch aggregation
* psi_bridge  - PSI on the same int8 bins through the unchanged `drift_detection.drift_psi` functions
* data        - W-2021-41 restaging, day-ordered roles, the held-out APP set, edge refit and binning
* scenarios   - controlled batch constructions (column / PPI-block shuffles, composition, injection)
* metrics     - tie-aware AUROC, app-cluster bootstrap, matched-rate thresholds, Wilson intervals

Nothing here trains a model or changes PSI, the Rust kernels, the validation gate or AWS code.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HSIM = ROOT / 'experiments' / 'android-historical-similarity'
for p in (ROOT, HSIM):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
