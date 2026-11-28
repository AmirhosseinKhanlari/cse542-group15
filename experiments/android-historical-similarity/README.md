# Application-level historical similarity for offline Android adware classification

The question is whether exact historical similarity to **other applications** adds predictive information to the existing Random Forest (RF) for **offline** classification of Android flows. Real-time serving is out of scope.

| Contribution | What | Status |
| --- | --- | --- |
| Systems (project track A) | Exact, memory-efficient per-app maximum retrieval over categorical (binned) flows: Rust plain bitmaps and the M4-M1 class-grouped RRR index, with no pruning | Implemented and tested; measured in the pilot and on the full reference |
| Auxiliary score for the RF (project track C, exploratory) | Lift from the classes of the reference *apps* that a flow closely matches, combined with the RF probability by a small fixed logistic model | Implemented; **exploratory pilot only**, not confirmatory (see [RESULTS.md](RESULTS.md)) |

- **Protocol** (frozen before any held-out label was examined): [docs/plans/offline-historical-similarity.md](../../docs/plans/offline-historical-similarity.md).
- **Implementation details:** [IMPLEMENTATION.md](IMPLEMENTATION.md).
- **Results:** [RESULTS.md](RESULTS.md).
- **Completed follow-up:** [recording-session overlap report](evidence/freeze_20261128/session_overlap.md). The [detector-calibration check](EXTERNAL-CHECK-PROTOCOL.md) is proposed future work.

## Layout

| Path | Contents |
| --- | --- |
| `hsim/` | Library: data (guarded loading), folds, reference, similarity, lift, combine, metrics, rf, pipeline, analysis |
| `scripts/phase0_baseline.py` | Verifies the saved baseline numbers, retrains the RF and compares it with the saved model (equivalent in distribution, not bit-identical), records sklearn behaviour |
| `scripts/run_pilot.py` | 25 cross-fitting folds; resumable per fold |
| `scripts/analyze_pilot.py` | All statistics from the stored fold arrays (no refits of RF or retrieval) |
| `scripts/systems.py` | Full-reference representation sizes, memory and throughput |
| `tests/test_hsim.py` | Tests 1–17 of the proposal, plus folds and an end-to-end smoke test (synthetic data) |
| `evidence/` | Small committed JSON summaries. Raw arrays stay outside Git, in `~/data/android-hsim/` |
| `../../rust/flow_index/src/mantis.rs` (`IndexView::app_max_batched`), `src/bin/mantis_bench.rs` (`appmax`), `tests/appmax.rs` | Rust kernel and its brute-force tests |

## Run

These commands need the cleaned, sorted dataset (`data-cleaning/output/flows_sorted.parquet`, Git-ignored), a Python environment with `requirements.txt` (scikit-learn **1.7.2**, NumPy 1.26), and a native build of `mantis_bench`. **Never** set `CSE542_ALLOW_FINAL_TEST`; the loaders refuse reserved captures. Every stage waits for the repository's admission rule: a 4 GiB host reserve plus its own estimate (4.5 GiB for retrieval stages, 5.5 GiB before each RF fit).

```sh
D=data-cleaning/output/flows_sorted.parquet          # or the shared checkout's copy
T=$HOME/data/android-hsim/rust-target
(cd rust/flow_index && CARGO_TARGET_DIR=$T cargo build --release --locked --offline --bin mantis_bench)
B=$T/release/mantis_bench

# Tests (synthetic; Rust-backed ones need HSIM_RUST_BIN)
HSIM_RUST_BIN=$B python -m unittest discover -s experiments/android-historical-similarity/tests
(cd rust/flow_index && cargo test --release --locked --offline --test appmax)

python experiments/android-historical-similarity/scripts/phase0_baseline.py --data $D --saved-results results --out ~/data/android-hsim/phase0_NEW
python experiments/android-historical-similarity/scripts/run_pilot.py --data $D --rust-bin $B --out ~/data/android-hsim/pilot_NEW
python experiments/android-historical-similarity/scripts/analyze_pilot.py --run ~/data/android-hsim/pilot_NEW
python experiments/android-historical-similarity/scripts/systems.py --data $D --rust-bin $B \
    --phase0 ~/data/android-hsim/phase0_NEW/phase0.json --out ~/data/android-hsim/systems_NEW
```

Use a new output directory for each run (`run_pilot.py` resumes in an existing one only when its settings match).

### Recording-session overlap (metadata only)

The session clock file is in commit `f86f66c8228a59be8337b2eebae0e6d0836b95e4` on `origin/data-cleaning-v2`, outside this branch's ancestry. On a fresh clone, fetch the branch without changing the checked-out tree:

```sh
git fetch https://github.com/AmirhosseinKhanlari/cse542-group15.git refs/heads/data-cleaning-v2
git show f86f66c8228a59be8337b2eebae0e6d0836b95e4:data-cleaning/output/per_app_summary.csv | shasum -a 256
# 3b8d53098b95f8a493597e272c3c5b2c780b598442fb3600871211e5b5740f30
```

```sh
E=experiments/android-historical-similarity
python "$E/scripts/session_overlap.py" --out "$HOME/data/android-hsim/session_NEW"
```

The session analysis needs only the timestamp summary, group metadata and original pilot fold assignments. It does not use the RF, flow parquet or pilot score arrays.
