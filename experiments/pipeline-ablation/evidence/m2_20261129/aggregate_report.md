# Aggregate report

25 run records (22 complete and verified); 3 failed, refused, incomplete or invalid entries (see failures.md). `n/a` = not applicable to the arm, `—` = unavailable.

## Quality by configuration (repeats pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share |
|---|---|---|---|---|---|---|---|---|
| arm=B0, execution.memory_budget_mib=1024 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=160 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=192 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=256 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0 | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0 | 3 | True | 0.6501 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0.657 ± 0 (n=3) | 0.5641 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0L, labels.backend=disk | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0L, labels.backend=disk | 3 | True | 0.6501 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0.657 ± 0 (n=3) | 0.5641 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0L, labels.backend=memory | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0L, labels.backend=memory | 3 | True | 0.6501 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0.657 ± 0 (n=3) | 0.5641 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0 ± 0 (n=3) |

## Systems by configuration (repeats pooled)

| configuration | runs | trace consistent | throughput_fps | latency_p50_ms | latency_p95_ms | latency_p99_ms | cpu_utilization | online_steady_rss_mib | pipeline_peak_mib | classifier_mib | training_peak_mib | train_fit_s | workload_build_s | retrieval_mib | labels_consumed | drift_alarms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0, execution.memory_budget_mib=1024 | 1 | True | 1.504e+05 ± 0 (n=1) | 3.137 ± 0 (n=1) | 3.337 ± 0 (n=1) | — | 0.1667 ± 0 (n=1) | 228 ± 0 (n=1) | 228.4 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0, execution.memory_budget_mib=160 | 1 | True | 1.487e+05 ± 0 (n=1) | 3.171 ± 0 (n=1) | 3.483 ± 0 (n=1) | — | 0.1668 ± 0 (n=1) | 163.5 ± 0 (n=1) | 167.1 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0, execution.memory_budget_mib=192 | 1 | True | 1.478e+05 ± 0 (n=1) | 3.17 ± 0 (n=1) | 3.427 ± 0 (n=1) | — | 0.1668 ± 0 (n=1) | 185.3 ± 0 (n=1) | 185.6 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0, execution.memory_budget_mib=256 | 1 | True | 1.486e+05 ± 0 (n=1) | 3.15 ± 0 (n=1) | 3.522 ± 0 (n=1) | — | 0.1669 ± 0 (n=1) | 226.2 ± 0 (n=1) | 226.5 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0 | 3 | True | 1.516e+05 ± 5.5e+02 (n=3) | 3.099 ± 0.029 (n=3) | 3.399 ± 0.057 (n=3) | — | 0.1668 ± 5.4e-05 (n=3) | 228 ± 0.024 (n=3) | 228.4 ± 0.0023 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |
| arm=B0 | 3 | True | 5.327e+04 ± 2e+02 (n=3) | 1.696 ± 0.0049 (n=3) | 1.903 ± 0.051 (n=3) | — | 0.1659 ± 0.00011 (n=3) | 210.9 ± 0.0078 (n=3) | 210.9 ± 0.006 (n=3) | 10.08 ± 0 (n=3) | 209.8 ± 0 (n=3) | 0.1496 ± 0 (n=3) | 32.63 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |
| arm=B0L, labels.backend=disk | 3 | True | 1.348e+05 ± 2.3e+03 (n=3) | 3.224 ± 0.013 (n=3) | 6.461 ± 0.1 (n=3) | — | 0.1589 ± 0.0003 (n=3) | 234.3 ± 0.072 (n=3) | 234.6 ± 0.092 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |
| arm=B0L, labels.backend=disk | 3 | True | 4.389e+04 ± 3.1e+02 (n=3) | 1.781 ± 0.0093 (n=3) | 4.5 ± 0.25 (n=3) | — | 0.1504 ± 0.0009 (n=3) | 216.7 ± 0.0098 (n=3) | 216.7 ± 0.0045 (n=3) | 10.08 ± 0 (n=3) | 209.8 ± 0 (n=3) | 0.1496 ± 0 (n=3) | 32.63 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |
| arm=B0L, labels.backend=memory | 3 | True | 1.475e+05 ± 7.7e+02 (n=3) | 3.195 ± 0.0065 (n=3) | 3.435 ± 0.071 (n=3) | — | 0.1668 ± 0.00016 (n=3) | 234.3 ± 0.11 (n=3) | 234.7 ± 0.086 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |
| arm=B0L, labels.backend=memory | 3 | True | 5.141e+04 ± 8.5e+02 (n=3) | 1.754 ± 0.022 (n=3) | 1.999 ± 0.11 (n=3) | — | 0.1659 ± 6.9e-05 (n=3) | 216.7 ± 0.009 (n=3) | 216.7 ± 0.006 (n=3) | 10.08 ± 0 (n=3) | 209.8 ± 0 (n=3) | 0.1496 ± 0 (n=3) | 32.63 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |

## Across seeds (repeats and seeds pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share | throughput_fps | pipeline_peak_mib |
|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0, execution.memory_budget_mib=1024 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) | 1.504e+05 ± 0 (n=1) | 228.4 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=160 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) | 1.487e+05 ± 0 (n=1) | 167.1 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=192 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) | 1.478e+05 ± 0 (n=1) | 185.6 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=256 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) | 1.486e+05 ± 0 (n=1) | 226.5 ± 0 (n=1) |
| arm=B0 | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.516e+05 ± 5.5e+02 (n=3) | 228.4 ± 0.0023 (n=3) |
| arm=B0 | 3 | True | 0.6501 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0.657 ± 0 (n=3) | 0.5641 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0 ± 0 (n=3) | 5.327e+04 ± 2e+02 (n=3) | 210.9 ± 0.006 (n=3) |
| arm=B0L, labels.backend=disk | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.348e+05 ± 2.3e+03 (n=3) | 234.6 ± 0.092 (n=3) |
| arm=B0L, labels.backend=disk | 3 | True | 0.6501 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0.657 ± 0 (n=3) | 0.5641 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0 ± 0 (n=3) | 4.389e+04 ± 3.1e+02 (n=3) | 216.7 ± 0.0045 (n=3) |
| arm=B0L, labels.backend=memory | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.475e+05 ± 7.7e+02 (n=3) | 234.7 ± 0.086 (n=3) |
| arm=B0L, labels.backend=memory | 3 | True | 0.6501 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0.657 ± 0 (n=3) | 0.5641 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0 ± 0 (n=3) | 5.141e+04 ± 8.5e+02 (n=3) | 216.7 ± 0.006 (n=3) |

## Per-component online critical path (P7, mean over repeats)

| configuration | read | infer | sink | other |
|---|---|---|---|---|
| arm=B0, execution.memory_budget_mib=1024 | 0.1127 s (45.2%) | 0.1299 s (52.1%) | 0.001265 s (0.5%) | 0.005381 s (2.2%) |
| arm=B0, execution.memory_budget_mib=160 | 0.1156 s (45.8%) | 0.1299 s (51.5%) | 0.001089 s (0.4%) | 0.005569 s (2.2%) |
| arm=B0, execution.memory_budget_mib=192 | 0.1152 s (45.4%) | 0.1314 s (51.8%) | 0.001307 s (0.5%) | 0.005585 s (2.2%) |
| arm=B0, execution.memory_budget_mib=256 | 0.1154 s (45.7%) | 0.13 s (51.5%) | 0.001302 s (0.5%) | 0.005636 s (2.2%) |
| arm=B0 | 0.1126 s (45.5%) | 0.1279 s (51.7%) | 0.00129 s (0.5%) | 0.005446 s (2.2%) |
| arm=B0 | 0.03842 s (58.5%) | 0.02428 s (37.0%) | 0.0005203 s (0.8%) | 0.002438 s (3.7%) |
| arm=B0L, labels.backend=disk | 0.1152 s (45.3%) | 0.1321 s (51.9%) | 0.001309 s (0.5%) | 0.005833 s (2.3%) |
| arm=B0L, labels.backend=disk | 0.03929 s (58.6%) | 0.02482 s (37.0%) | 0.0005072 s (0.8%) | 0.002392 s (3.6%) |
| arm=B0L, labels.backend=memory | 0.114 s (45.6%) | 0.1293 s (51.7%) | 0.001294 s (0.5%) | 0.005557 s (2.2%) |
| arm=B0L, labels.backend=memory | 0.03926 s (59.0%) | 0.0243 s (36.5%) | 0.0005147 s (0.8%) | 0.002491 s (3.7%) |

## Throughput, memory and accuracy trade-offs (per run)

| cell | arm | flows/s | pipeline peak MiB | classifier MiB | macro-F1 | fit s |
|---|---|---|---|---|---|---|
| B0-63b1d11fe15d | B0 | 1.522e+05 | 228.4 | 18.13 | 0.7243 | 2.248 |
| B0-d23b576f4a36 | B0 | 1.513e+05 | 228.4 | 18.13 | 0.7243 | 2.248 |
| B0-f7bbd1f7412a | B0 | 1.513e+05 | 228.4 | 18.13 | 0.7243 | 2.248 |
| B0L-0972f8961143 | B0L | 1.357e+05 | 234.6 | 18.13 | 0.7243 | 2.248 |
| B0L-319ce83d020e | B0L | 1.466e+05 | 234.8 | 18.13 | 0.7243 | 2.248 |
| B0L-6231d91e8176 | B0L | 1.481e+05 | 234.6 | 18.13 | 0.7243 | 2.248 |
| B0L-6333355a2011 | B0L | 1.323e+05 | 234.6 | 18.13 | 0.7243 | 2.248 |
| B0L-86b7c2c9524b | B0L | 1.365e+05 | 234.7 | 18.13 | 0.7243 | 2.248 |
| B0L-aeb87412f854 | B0L | 1.477e+05 | 234.6 | 18.13 | 0.7243 | 2.248 |
| B0-1333f82b6515 | B0 | 5.35e+04 | 210.9 | 10.08 | 0.5928 | 0.1496 |
| B0-4e5041dbc1d1 | B0 | 5.323e+04 | 210.9 | 10.08 | 0.5928 | 0.1496 |
| B0-ee4de0baea6a | B0 | 5.31e+04 | 210.9 | 10.08 | 0.5928 | 0.1496 |
| B0L-1db6dc11edc7 | B0L | 5.043e+04 | 216.7 | 10.08 | 0.5928 | 0.1496 |
| B0L-6dd045267ca7 | B0L | 5.189e+04 | 216.7 | 10.08 | 0.5928 | 0.1496 |
| B0L-7520ce020472 | B0L | 4.374e+04 | 216.7 | 10.08 | 0.5928 | 0.1496 |
| B0L-aac785d607fd | B0L | 5.19e+04 | 216.7 | 10.08 | 0.5928 | 0.1496 |
| B0L-be5e1a4fe44c | B0L | 4.424e+04 | 216.7 | 10.08 | 0.5928 | 0.1496 |
| B0L-d6e519504e87 | B0L | 4.369e+04 | 216.7 | 10.08 | 0.5928 | 0.1496 |
| B0-01f16547ea44 | B0 | 1.504e+05 | 228.4 | 18.13 | 0.7243 | 2.248 |
| B0-6715275b21b2 | B0 | 1.486e+05 | 226.5 | 18.13 | 0.7243 | 2.248 |
| B0-ac385194bf82 | B0 | 1.478e+05 | 185.6 | 18.13 | 0.7243 | 2.248 |
| B0-fe0ed255b85a | B0 | 1.487e+05 | 167.1 | 18.13 | 0.7243 | 2.248 |

## Scaling over execution.memory_budget_mib

| execution.memory_budget_mib | runs | flows/s | pipeline peak MiB | classifier MiB | macro-F1 | fit s |
|---|---|---|---|---|---|---|
| 160 | 1 | 1.487e+05 | 167.1 | 18.13 | 0.7243 | 2.248 |
| 192 | 1 | 1.478e+05 | 185.6 | 18.13 | 0.7243 | 2.248 |
| 256 | 1 | 1.486e+05 | 226.5 | 18.13 | 0.7243 | 2.248 |
| 1024 | 1 | 1.504e+05 | 228.4 | 18.13 | 0.7243 | 2.248 |

## Ingestion and offline preprocessing (per run)

| cell | strategy | workload build s (offline) | artifact MiB | load s | preload s | replay read s | read share | read flows/s | bytes read MiB | end-to-end s | process peak MiB | cgroup peak MiB (incl. page cache) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0-63b1d11fe15d | materialized_stream | 61.13 | 11.61 | 0.05385 | 0 | 0.1257 | 0.4581 | 3.182e+05 | 5.528 | 0.3398 | 228.4 | 334.1 |
| B0-d23b576f4a36 | materialized_stream | 61.13 | 11.61 | 0.0447 | 0 | 0.1218 | 0.4537 | 3.285e+05 | 5.528 | 0.3134 | 228.4 | 334.1 |
| B0-f7bbd1f7412a | materialized_stream | 61.13 | 11.61 | 0.04629 | 0 | 0.122 | 0.4543 | 3.278e+05 | 5.528 | 0.3152 | 228.4 | 334.5 |
| B0L-0972f8961143 | materialized_stream | 61.13 | 11.61 | 0.07088 | 0 | 0.122 | 0.414 | 3.278e+05 | 5.528 | 0.3666 | 234.6 | 342.9 |
| B0L-319ce83d020e | materialized_stream | 61.13 | 11.61 | 0.07014 | 0 | 0.1228 | 0.4493 | 3.258e+05 | 5.528 | 0.3455 | 234.8 | 342.1 |
| B0L-6231d91e8176 | materialized_stream | 61.13 | 11.61 | 0.07004 | 0 | 0.1217 | 0.4495 | 3.286e+05 | 5.528 | 0.3431 | 234.6 | 342.2 |
| B0L-6333355a2011 | materialized_stream | 61.13 | 11.61 | 0.07083 | 0 | 0.1248 | 0.4122 | 3.204e+05 | 5.528 | 0.3748 | 234.6 | 343.2 |
| B0L-86b7c2c9524b | materialized_stream | 61.13 | 11.61 | 0.07105 | 0 | 0.122 | 0.4158 | 3.279e+05 | 5.528 | 0.3651 | 234.7 | 343 |
| B0L-aeb87412f854 | materialized_stream | 61.13 | 11.61 | 0.07054 | 0 | 0.1211 | 0.4462 | 3.304e+05 | 5.528 | 0.3441 | 234.6 | 342.3 |
| B0-1333f82b6515 | materialized_stream | 32.63 | 2.372 | 0.0298 | 0 | 0.04557 | 0.5891 | 8.777e+04 | 0.8848 | 0.1078 | 210.9 | 299.6 |
| B0-4e5041dbc1d1 | materialized_stream | 32.63 | 2.372 | 0.02983 | 0 | 0.04515 | 0.5812 | 8.86e+04 | 0.8848 | 0.1081 | 210.9 | 299.3 |
| B0-ee4de0baea6a | materialized_stream | 32.63 | 2.372 | 0.02991 | 0 | 0.04556 | 0.584 | 8.779e+04 | 0.8848 | 0.1087 | 210.9 | 299.7 |
| B0L-1db6dc11edc7 | materialized_stream | 32.63 | 2.372 | 0.0521 | 0 | 0.04566 | 0.5751 | 8.76e+04 | 0.8848 | 0.1331 | 216.7 | 306.9 |
| B0L-6dd045267ca7 | materialized_stream | 32.63 | 2.372 | 0.05257 | 0 | 0.04467 | 0.579 | 8.954e+04 | 0.8848 | 0.1315 | 216.7 | 306.9 |
| B0L-7520ce020472 | materialized_stream | 32.63 | 2.372 | 0.05249 | 0 | 0.04514 | 0.4921 | 8.862e+04 | 0.8848 | 0.1442 | 216.7 | 307.1 |
| B0L-aac785d607fd | materialized_stream | 32.63 | 2.372 | 0.05193 | 0 | 0.04439 | 0.5755 | 9.012e+04 | 0.8848 | 0.1309 | 216.7 | 307.2 |
| B0L-be5e1a4fe44c | materialized_stream | 32.63 | 2.372 | 0.05247 | 0 | 0.0449 | 0.4973 | 8.909e+04 | 0.8848 | 0.1429 | 216.7 | 307 |
| B0L-d6e519504e87 | materialized_stream | 32.63 | 2.372 | 0.05151 | 0 | 0.0448 | 0.4886 | 8.928e+04 | 0.8848 | 0.1431 | 216.7 | 307.1 |
| B0-01f16547ea44 | materialized_stream | 61.13 | 11.61 | 0.04422 | 0 | 0.1221 | 0.4521 | 3.275e+05 | 5.528 | 0.3146 | 228.4 | 334.9 |
| B0-6715275b21b2 | materialized_stream | 61.13 | 11.61 | 0.05168 | 0 | 0.1255 | 0.4573 | 3.187e+05 | 5.528 | 0.3266 | 226.5 | 256 |
| B0-ac385194bf82 | materialized_stream | 61.13 | 11.61 | 0.05679 | 0 | 0.1258 | 0.4543 | 3.181e+05 | 5.528 | 0.3345 | 185.6 | 192 |
| B0-fe0ed255b85a | materialized_stream | 61.13 | 11.61 | 0.05519 | 0 | 0.1269 | 0.4583 | 3.152e+05 | 5.528 | 0.3345 | 167.1 | 160 |

## Correctness: prediction traces by workload and model

Runs sharing a workload and a model must produce one trace digest, whatever the repeat, ingestion strategy or executor (more than one digest is a correctness failure).

| workload | model | distinct digests | digests |
|---|---|---|---|
| 165ae9a97eba | 1573ab4d4ef4 | 1 | 71221415125e: 13 runs |
| 3f522bc25ccc | 528bc4772bd9 | 1 | 0638a45479aa: 9 runs |
