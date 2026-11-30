# Final-evaluation analysis environment (uv)

Scoped to the offline analysis of the final AWS evaluation; the scheduler, runner and AWS guests keep their own
requirements files. Pins are copied from `configs/runner/requirements-guest-m6.txt` (pyspark/py4j omitted).

```sh
cd envs/final-analysis && uv sync --frozen && cd ../..      # Python 3.12; creates envs/final-analysis/.venv
PY=envs/final-analysis/.venv/bin/python
$PY -m unittest tests.test_final_tables tests.test_reverify_budget tests.test_scheduler_inputs tests.test_faiss_knn
```

Verified on macOS arm64 (2026-11-30): all pins install from wheels, and the environment reproduces the CAL-d1
reconstruction and the result tables byte for byte. On Linux x86_64 the same lock applies. Commands that use it are
in `docs/plans/final-results-handoff.md`.
