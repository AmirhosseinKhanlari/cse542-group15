# Archived dependency snapshots

Pinned requirements files that were the installation source of executed campaigns. They are kept for provenance
(archived submissions and evidence records name them) and are **not** installation sources: the canonical
declaration is the repository's `pyproject.toml` + `uv.lock` (see the root README).

| File | Campaign | uv equivalent |
|---|---|---|
| `requirements-guest-m6.txt` | final AWS evaluation (2026-11-30, commit `78cd301`) | core + `aws` + `faiss` + `spark` (same 16 top-level pins; uv.lock also pins the transitive packages, which the original guests resolved at install time and did not record) |
| `retrieval-requirements-guest.txt` | final retrieval-scalability harness | `--only-group retrieval-harness` |
| `requirements-guest.txt` | scheduler runner, EC2 smokes, M1–M4 containers | core + `aws` |
| `requirements-flow-retrieval.txt` | retrieval benchmark / Spark PSI (2026-11-25/26) | core (differs: joblib 1.5.2 → 1.6.0, PyYAML 6.0.4 → 6.0.2, aligned with the final evaluation) |
| `requirements-spark.txt` | Spark PSI development suite (2026-11-26) | `spark` |
| `aws-mantis-integration-requirements.txt` | AWS Mantis/Rust integration (2026-11-27/28) | core subset |
