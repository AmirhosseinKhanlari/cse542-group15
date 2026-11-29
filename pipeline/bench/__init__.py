"""First-class experiment framework: registry, unified runner, measurement, run records and aggregation.

- `measure`: `PhaseMeter` (wall, CPU, process RSS, VmHWM, cgroup v2), host and software identity.
- `record`: the run-record schema (version 1), explicit not-applicable / unavailable markers, validation, reading.
- `registry`: experiment families and arms (configs/bench/families.yaml), config resolution, dependency rules,
  matrix expansion with deterministic cell ids.
- `phases`: the measured phase entry points (workload, train, online, evaluate) run as separate processes.
- `runner`: single runs and matrices; dry-run, resume, skip-verified, retry-failed; local and container executors;
  job export for an external (AWS) orchestrator.
- `aggregate`: tables from raw run records, without modifying them.

Entry point: `python -m pipeline.bench --help`. Guide: docs/developer/experiment-framework.md.
"""
