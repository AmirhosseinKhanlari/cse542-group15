# Aggregate report

9 run records (7 complete and verified); 3 failed, refused, incomplete or invalid entries (see failures.md). `n/a` = not applicable to the arm, `—` = unavailable.

## Quality by configuration (repeats pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share |
|---|---|---|---|---|---|---|---|---|
| arm=B0 | 2 | True | 0.6429 ± 0 (n=2) | 0.6004 ± 0 (n=2) | 0.7023 ± 0 (n=2) | 0.568 ± 0 (n=2) | 0.6004 ± 0 (n=2) | 0 ± 0 (n=2) |
| arm=B1 | 2 | True | 0.6429 ± 0 (n=2) | 0.6004 ± 0 (n=2) | 0.7023 ± 0 (n=2) | 0.568 ± 0 (n=2) | 0.6004 ± 0 (n=2) | 0 ± 0 (n=2) |
| arm=B2r | 1 | True | 0.6465 ± 0 (n=1) | 0.6046 ± 0 (n=1) | 0.7085 ± 0 (n=1) | 0.5711 ± 0 (n=1) | 0.6046 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B3 | 1 | True | 0.645 ± 0 (n=1) | 0.603 ± 0 (n=1) | 0.7193 ± 0 (n=1) | 0.5678 ± 0 (n=1) | 0.603 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B4 | 1 | True | 0.6429 ± 0 (n=1) | 0.6004 ± 0 (n=1) | 0.7023 ± 0 (n=1) | 0.568 ± 0 (n=1) | 0.6004 ± 0 (n=1) | 0 ± 0 (n=1) |

## Systems by configuration (repeats pooled)

| configuration | runs | trace consistent | throughput_fps | latency_p50_ms | latency_p95_ms | latency_p99_ms | cpu_utilization | online_steady_rss_mib | pipeline_peak_mib | classifier_mib | training_peak_mib | train_fit_s | workload_build_s | retrieval_mib | labels_consumed | drift_alarms | monitor_ms_per_batch | alarm_rate | null_check_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0 | 2 | True | 2.321e+04 ± 2.4e+03 (n=2) | 3.318 ± 0.37 (n=2) | 7.863 ± 1 (n=2) | — | 0.1262 ± 0.0012 (n=2) | 218.5 ± 0.2 (n=2) | 220.1 ± 0.088 (n=2) | 10.06 ± 0 (n=2) | 218 ± 0 (n=2) | 0.3021 ± 0 (n=2) | — | n/a | 0 ± 0 (n=2) | n/a | n/a | n/a | n/a |
| arm=B1 | 2 | True | 8933 ± 5e+02 (n=2) | 9.014 ± 0.12 (n=2) | 14.33 ± 2.4 (n=2) | — | 0.1266 ± 0.0012 (n=2) | 213.9 ± 0.24 (n=2) | 216.9 ± 3.1 (n=2) | 10.06 ± 0 (n=2) | 218 ± 0 (n=2) | 0.3021 ± 0 (n=2) | — | n/a | 0 ± 0 (n=2) | 4 ± 0 (n=2) | 6.404 ± 0.11 (n=2) | 0.09524 ± 0 (n=2) | 0.03 ± 0 (n=2) |
| arm=B2r | 1 | True | 2025 ± 0 (n=1) | 9.439 ± 0 (n=1) | 15.58 ± 0 (n=1) | — | 0.1319 ± 0 (n=1) | 245.4 ± 0 (n=1) | 250.4 ± 0 (n=1) | 10.06 ± 0 (n=1) | 218 ± 0 (n=1) | 0.3021 ± 0 (n=1) | — | n/a | 135 ± 0 (n=1) | 4 ± 0 (n=1) | 6.69 ± 0 (n=1) | 0.09524 ± 0 (n=1) | 0.03 ± 0 (n=1) |
| arm=B3 | 1 | True | 1524 ± 0 (n=1) | 15.11 ± 0 (n=1) | 21.04 ± 0 (n=1) | — | 0.1341 ± 0 (n=1) | 264.7 ± 0 (n=1) | 266.8 ± 0 (n=1) | 10.06 ± 0 (n=1) | 218 ± 0 (n=1) | 0.3021 ± 0 (n=1) | — | n/a | 55 ± 0 (n=1) | 5 ± 0 (n=1) | 9.274 ± 0 (n=1) | 0.119 ± 0 (n=1) | 0.03 ± 0 (n=1) |
| arm=B4 | 1 | True | 6468 ± 0 (n=1) | 14.14 ± 0 (n=1) | 21.66 ± 0 (n=1) | — | 0.1225 ± 0 (n=1) | 213.6 ± 0 (n=1) | 219.2 ± 0 (n=1) | 10.06 ± 0 (n=1) | 218 ± 0 (n=1) | 0.3021 ± 0 (n=1) | — | n/a | 0 ± 0 (n=1) | 4 ± 0 (n=1) | 8.719 ± 0 (n=1) | 0.09524 ± 0 (n=1) | 0.03 ± 0 (n=1) |

## Across seeds (repeats and seeds pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share | throughput_fps | pipeline_peak_mib |
|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0 | 2 | True | 0.6429 ± 0 (n=2) | 0.6004 ± 0 (n=2) | 0.7023 ± 0 (n=2) | 0.568 ± 0 (n=2) | 0.6004 ± 0 (n=2) | 0 ± 0 (n=2) | 2.321e+04 ± 2.4e+03 (n=2) | 220.1 ± 0.088 (n=2) |
| arm=B1 | 2 | True | 0.6429 ± 0 (n=2) | 0.6004 ± 0 (n=2) | 0.7023 ± 0 (n=2) | 0.568 ± 0 (n=2) | 0.6004 ± 0 (n=2) | 0 ± 0 (n=2) | 8933 ± 5e+02 (n=2) | 216.9 ± 3.1 (n=2) |
| arm=B2r | 1 | True | 0.6465 ± 0 (n=1) | 0.6046 ± 0 (n=1) | 0.7085 ± 0 (n=1) | 0.5711 ± 0 (n=1) | 0.6046 ± 0 (n=1) | 0 ± 0 (n=1) | 2025 ± 0 (n=1) | 250.4 ± 0 (n=1) |
| arm=B3 | 1 | True | 0.645 ± 0 (n=1) | 0.603 ± 0 (n=1) | 0.7193 ± 0 (n=1) | 0.5678 ± 0 (n=1) | 0.603 ± 0 (n=1) | 0 ± 0 (n=1) | 1524 ± 0 (n=1) | 266.8 ± 0 (n=1) |
| arm=B4 | 1 | True | 0.6429 ± 0 (n=1) | 0.6004 ± 0 (n=1) | 0.7023 ± 0 (n=1) | 0.568 ± 0 (n=1) | 0.6004 ± 0 (n=1) | 0 ± 0 (n=1) | 6468 ± 0 (n=1) | 219.2 ± 0 (n=1) |

## Per-component online critical path (P7, mean over repeats)

| configuration | read | infer | sink | monitor | labels | update | other |
|---|---|---|---|---|---|---|---|
| arm=B0 | 0.08348 s (55.1%) | 0.05927 s (39.1%) | 0.0005965 s (0.4%) | 6.146e-06 s (0.0%) | 6.665e-05 s (0.0%) | — | 0.008167 s (5.4%) |
| arm=B1 | 0.08518 s (21.7%) | 0.05599 s (14.3%) | 0.0006634 s (0.2%) | 0.237 s (60.4%) | 6.4e-05 s (0.0%) | — | 0.01358 s (3.5%) |
| arm=B2r | 0.08017 s (4.6%) | 0.0612 s (3.5%) | 0.0006458 s (0.0%) | 0.2475 s (14.3%) | 0.006737 s (0.4%) | 1.32 s (76.4%) | 0.01183 s (0.7%) |
| arm=B3 | 0.1204 s (5.2%) | 0.08315 s (3.6%) | 0.001011 s (0.0%) | 0.3431 s (14.9%) | 0.01481 s (0.6%) | 1.724 s (75.1%) | 0.01035 s (0.5%) |
| arm=B4 | 0.09777 s (18.1%) | 0.07068 s (13.1%) | 0.000841 s (0.2%) | 0.3226 s (59.6%) | 0.003564 s (0.7%) | 0.03101 s (5.7%) | 0.01466 s (2.7%) |

## Throughput, memory and accuracy trade-offs (per run)

| cell | arm | flows/s | pipeline peak MiB | classifier MiB | macro-F1 | fit s |
|---|---|---|---|---|---|---|
| B0-7ede70af618c | B0 | 2.151e+04 | 220.1 | 10.06 | 0.6004 | 0.3021 |
| B0-4cf78b51629c | B0 | 2.491e+04 | 220.2 | 10.06 | 0.6004 | 0.3021 |
| B1-c4ba56c4bbd4 | B1 | 8576 | 219.1 | 10.06 | 0.6004 | 0.3021 |
| B1-159378810f7c | B1 | 9290 | 214.7 | 10.06 | 0.6004 | 0.3021 |
| B3-9b337484351c | B3 | 1524 | 266.8 | 10.06 | 0.603 | 0.3021 |
| B2r-e05431e6b2bf | B2r | 2025 | 250.4 | 10.06 | 0.6046 | 0.3021 |
| B4-4fcb901577b8 | B4 | 6468 | 219.2 | 10.06 | 0.6004 | 0.3021 |

## Ingestion and offline preprocessing (per run)

| cell | strategy | workload build s (offline) | artifact MiB | load s | preload s | replay read s | read share | read flows/s | bytes read MiB | end-to-end s | process peak MiB | cgroup peak MiB (incl. page cache) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0-7ede70af618c | materialized_stream |  | 2.372 | 0.06449 | 0 | 0.1043 | 0.5687 | 3.835e+04 | 0.8848 | 0.2536 | 220.1 |  |
| B0-4cf78b51629c | materialized_stream |  | 2.372 | 0.04989 | 0 | 0.08503 | 0.5298 | 4.704e+04 | 0.8848 | 0.2156 | 220.2 |  |
| B1-c4ba56c4bbd4 | materialized_stream |  | 2.372 | 0.06084 | 0 | 0.1028 | 0.2194 | 3.889e+04 | 0.8848 | 0.5245 | 219.1 |  |
| B1-159378810f7c | materialized_stream |  | 2.372 | 0.05449 | 0 | 0.09009 | 0.2145 | 4.44e+04 | 0.8848 | 0.4854 | 214.7 |  |
| B3-9b337484351c | materialized_stream |  | 2.372 | 0.2089 | 0 | 0.1324 | 0.05242 | 3.022e+04 | 0.8848 | 2.583 | 266.8 |  |
| B2r-e05431e6b2bf | materialized_stream |  | 2.372 | 0.1731 | 0 | 0.08972 | 0.04639 | 4.458e+04 | 0.8848 | 1.962 | 250.4 |  |
| B4-4fcb901577b8 | materialized_stream |  | 2.372 | 0.3559 | 0 | 0.1122 | 0.1807 | 3.565e+04 | 0.8848 | 0.9932 | 219.2 |  |

## Correctness: prediction traces by workload, model and adaptation

Runs sharing a workload, a model and an adaptation identity (frozen for B0 / B0L / B1) must produce one trace digest, whatever the repeat, ingestion strategy, memory cap or executor (more than one digest is a correctness failure).

| workload | model | adaptation | distinct digests | digests |
|---|---|---|---|---|
| 3f522bc25ccc | 616a409004c7 | 43009bfb586a | 1 | f3f48e387656: 1 runs |
| 3f522bc25ccc | 616a409004c7 | d941cfb44066 | 1 | e1d72b02f165: 1 runs |
| 3f522bc25ccc | 616a409004c7 | e8cf09633389 | 1 | 0bea649fc3e5: 1 runs |
| 3f522bc25ccc | 616a409004c7 | frozen | 1 | f3f48e387656: 4 runs |
