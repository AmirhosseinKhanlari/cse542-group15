"""Reproducible workload generation for the ablation pipeline (CESNET-TLS22 first).

A *workload* is a directory of immutable, hash-pinned artifacts: per-role, per-day feature shards with no labels,
separate label sidecars, a versioned feature schema, a deterministic batch schedule, a label-release plan and a
manifest. Every experimental configuration consumes the same workload, so configurations differ only in the
components they enable. See docs/developer/workload-generator.md and docs/plans/pipeline-ablation-architecture.md.

Modules:
- `spec`: workload specification (YAML or JSON), validation and canonical form.
- `source`: `DaySource` interface; `HDF5DaySource` (PyTables) and `ArrayDaySource` (in memory, for tests).
- `generate`: `build(spec, source, out)`, the bounded two-pass generator.
- `manifest`: hashing, content digests, `verify`.
- `reader`: `Workload`, `StreamReader` (features only), `LabelOracle` (coordinator only) and `EvaluationLabels`.
"""
