# Artifact index

**Published package (current): `s3://cse542-g15/results/final-evaluation/v2/`** (private; profile `cse542`, region
`us-east-2`; layout and download commands in [final-results-handoff §2–3](../plans/final-results-handoff.md#2-quick-start)).
`v1/` is the first publication, kept unchanged and superseded (see [07](07-execution-cost-audit.md#failures-and-recoveries)).
Raw attempts stay in their deployment prefixes `s3://cse542-g15/results/pipeline_runner/<run id>/attempts/<job id>/<attempt>/files/`.

**Machine-readable index of every scheduled job:** [`tables/artifact_index.csv`](tables/artifact_index.csv), with
`family, matrix, arm, axes, cell_id, job_id, run_id, outcome, config, workload_spec, model_seed, repeat, raw_s3,
reproduce_local`. Filter it by `matrix` / `arm` / `cell_id`; `superseded_by` marks the two failed-then-rerun deployments.

## Commits, configurations, environment

| Item | Value |
|---|---|
| Launch commit / tag | `78cd301` / `final-evaluation-launch-r2` (systems, retraining, P1, failed retrieval and Spark runs) |
| Retrieval relaunch | `18fd13d` (staging fix only) |
| Spark rerun | `b9976e7` / `final-evaluation-spark-fix` (multi-host S3 input) |
| Frozen register | `configs/bench/preregistration.yaml` (copy in `metadata/` of the package) |
| Matrices | `configs/bench/final/*.yaml`, inventory `configs/bench/final/inventory.json`; deployments `configs/final-experiments/final/aws/*.yaml` |
| Retrieval jobs | `configs/final-experiments/submissions/p0-retrieval.yaml`; binary `mantis_bench` SHA-256 `eca94058…897e` |
| Guest environment | `configs/archive/environments/requirements-guest-m6.txt` (= uv core + `aws` + `faiss` + `spark`) + OpenJDK 17; Ubuntu 24.04 AMI `ami-09cdee81def788c75` |
| Hardware | m7i-flex.large (2 vCPU Xeon 8488C, 8 GiB), t3.small coordinators; `metadata/hardware.json` |
| Raw input | `s3://cse542-g15/datasets/cesnet-tls22/v1/raw/CESNET-TLS22-XS.h5`, SHA-256 `b8292b40…fdd` |
| Analysis environment | root `pyproject.toml` + `uv.lock`, groups `aws`, `faiss`, `analysis` (guest pins; the original analysis used the equivalent `envs/final-analysis` project, folded into the root at `final-candidate-v2`) |
| Reproduction campaigns | Runs 2 and 3: commit `dc335cc` / tag `repro-launch-v2`, `uv.lock`; configs `configs/reproducibility/run-00{2,3}/aws/*.yaml` (`CHANGES.diff` vs Run 1); driver `configs/reproducibility/campaign.sh`; protocol `docs/plans/reproducibility-protocol.md` |
| Reproduction results | raw: `s3://cse542-g15/results/reproducibility/run-002/`, `run-003/`; comparison package: `s3://cse542-g15/results/reproducibility/comparison/`; summary: [10-reproducibility](10-reproducibility.md), `tables/repro_*.csv` |

## Key conclusions → evidence

| Conclusion | Package table(s) (`…/v2/` +) | Cells (cell id / job id) | Deployment raw prefix |
|---|---|---|---|
| ck-stream ≈ ck speed with 3.2–3.5× smaller build peak at 5M; RRR smallest, 44–77× slower in R12 | `tables/summary/retrieval_summary.csv`, `tables/per-run/retrieval_runs.csv` | `R12-<rows>-<fs>-rep<k>` | `pipeline_runner/final-retrieval-202611300321/` |
| R3 cap frontier (only rrr at 256 MiB, 5M FS-B) | `tables/per-run/retrieval_runs.csv` (`experiment=R3`) | `R3-5000000-B-cap256`, `R3-2000000-B-cap128`, … | same |
| B2 / B3 / B-orc vs frozen on S1; timing and gate contrasts | `tables/summary/paired_claims.csv`, `paired_differences.csv` | matrices `e5-retraining-s1`, `e5-gate-s1`, `e5-trigger-s0*` (per-cell ids in `artifact_index.csv`) | `pipeline_runner/final-retraining-202611300250/` |
| Early evidence checks vs 13 fitted candidates judged per run | raw `run.json`: `adaptation.update_log`, `adaptation.update_opportunities.decisions_by_reason`; the two summary rejection counters alone do not separate pre-fit from post-fit | `e5-gate-s1` B4, `e5-retraining-s0` B4 | same |
| B3 OOM ≤ 1,024 MiB; refit-transient diagnosis | `outcomes/oom.csv`, `tables/per-run/pipeline_runs.csv` | `B3-b314a87a2450` (job `B3-b314a87a2450.8d655dbbac`; its `events.jsonl` holds the per-batch memory trace) | same |
| B4 completes at 1,024 MiB | `outcomes/recovered.csv` | `B4-42c5571c5a4b.311108ee03` | same |
| EC2 OOM positive control | `outcomes/oom.csv` (label `oom-probe-ec2`) | `B0-ccde1fa5abea.8f9873d65f` (128 MiB) | `pipeline_runner/final-systems-p0-202611300248/` |
| 20 × 4,096 forest: macro-F1 0.807; 40 × 4,096 refused | `tables/summary/pipeline_summary.csv` (`e4b-fixed-memory`), `outcomes/refused.csv` | `Rk-3cf7f54d91d5` (seed 42), `Rk-0b405dc1fd97` (43), `Rk-7562eae3563a` (44) | `pipeline_runner/final-p1-202611300251/` |
| FAISS familiarity costs 30×, identical predictions | `tables/summary/pipeline_summary.csv`, `paired_differences.csv` (`e4-retrieval`) | Rk `Rk-93fb83808910` (repeat 0) … `Rk-eda3c570eab3`; R0 in `e4-retrieval-baseline` | `pipeline_runner/final-systems-p0-202611300248/` |
| PSI + kNN contrast; CAL d1 reconstruction | `tables/summary/psi_knn_*.csv`, `metadata/cal-d1/*.json` | S0 `Rk-93fb83808910`; S1 `Rk-615d0042125c` (f0), `Rk-9890419c66fb` (f1), `Rk-398ae241a359` (f2), `Rk-78c31b24b24e` (f3), `Rk-6479b16e8b28` (f4) | systems and P1 prefixes |
| Spark gangs 3,765 → 8,142 flows/s | `tables/summary/spark_scaling.csv`, `aws_costs_s3.csv` | `B1d-a1fd0fa9e76c.0b1ad0aacd` (1+1), `B1d-78bfac0be94c.2f69e776d9` (1+3); staged input under `distributed-inputs/` | `pipeline_runner/final-spark-202611300500/` |
| Spark failure evidence | `outcomes/failed.csv` | `B1d-*.e2298be96a`, `B1d-*.4a6dea9d68` (`logs/online.log`) | `pipeline_runner/final-spark-202611300428/` |
| E1 materialization 3.5×, break-even 1.4–1.7 across campaigns | `tables/summary/pipeline_summary.csv`, matched per-run E1 read/build times; historical `e1_break_even.csv` mixes strategies | `e1-ingestion` cells | systems prefix |
| Cost ≈ $2.42, 29.4 node-hours | `tables/summary/aws_costs*.csv` | — | CloudTrail + launch records |
| Audit 218 ok / 0 missing / 15 identity checks | `manifests/matrix_audit*.csv`, `manifests/inventory.csv`, `manifests/SHA256SUMS` | all | all |

## Reproduce

```sh
# one pipeline cell locally (needs the pinned XS file at results/inputs/raw/CESNET-TLS22-XS.h5)
python -m pipeline.bench matrix configs/bench/final/e4b-fixed-memory.yaml --only Rk-3cf7f54d91d5 --results results/repro
# the whole analysis from the raw deployment prefixes (hash-verified), then publish a NEW version
configs/final-experiments/tools/resume_final.sh collect   # or: python -m experiments.final_collect <run ids>
configs/final-experiments/tools/resume_final.sh analyze   # tables, PSI+kNN, audit
python -m experiments.final_costs && python -m experiments.final_key_results && python -m experiments.final_figures
python -m experiments.final_publish --prefix s3://cse542-g15/results/final-evaluation/v3/ --supersedes "..."
```

AWS re-execution of a deployment uses `configs/final-experiments/tools/launch_final.sh <config> <new run id>` and needs
owner approval ([execution handoff §5](../plans/final-evaluation-handoff.md#5-expected-outcomes-retries-and-approvals)).
## 2026-12-03 research closure packages

These are separate from the historical final-evaluation package above. Both were written create-only and
every object was downloaded independently and SHA-256 verified after Opus review and owner approval.

| Package | Private S3 prefix | Objects | Root `SHA256SUMS` SHA-256 |
|---|---|---:|---|
| Adaptive PSI fixed-trace screen | `s3://cse542-g15/results/research/adaptive-psi/trace-run-20261203-local9/` | 18 | `84769368597fec14498f6cf039a198370c9377f75f1adb7bf2effd17798a35ec` |
| Exploratory MSE evaluation | `s3://cse542-g15/results/research/mse-evaluation/run-20261203-local1/` | 22 | `169af58680d1e7891c70b73a9a29a17e4ebca9affda06bc232408a30dd24df45` |

The adaptive publication copy replaces the personal absolute config path in the run manifest with a
repository-relative path and has regenerated publication checksums; the original Git evidence and source
output checksums remain intact. See [adaptive publication details](../research/adaptive-psi-trace-screen/publication-manifest.md)
and [MSE publication details](../research/mse-evaluation/publication-manifest.md). The bundled reports
and proposals are snapshots at upload time; Git contains the subsequent publication records.
