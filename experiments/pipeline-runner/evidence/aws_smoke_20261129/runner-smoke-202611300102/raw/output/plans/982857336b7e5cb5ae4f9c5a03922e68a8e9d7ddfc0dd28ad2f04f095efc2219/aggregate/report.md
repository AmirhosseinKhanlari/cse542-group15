# Aggregate report

10 run records (8 complete and verified); 2 failed, refused, incomplete or invalid entries (see failures.md). `n/a` = not applicable to the arm, `—` = unavailable.

## Quality by configuration (repeats pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share |
|---|---|---|---|---|---|---|---|---|
| arm=B0 | 3 | True | 0.6501 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0.657 ± 0 (n=3) | 0.5641 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1 | 2 | True | 0.6501 ± 0 (n=2) | 0.5928 ± 0 (n=2) | 0.657 ± 0 (n=2) | 0.5641 ± 0 (n=2) | 0.5928 ± 0 (n=2) | 0 ± 0 (n=2) |
| arm=B2r | 1 | True | 0.6532 ± 0 (n=1) | 0.5968 ± 0 (n=1) | 0.6619 ± 0 (n=1) | 0.5671 ± 0 (n=1) | 0.5968 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B3 | 1 | True | 0.6465 ± 0 (n=1) | 0.586 ± 0 (n=1) | 0.644 ± 0 (n=1) | 0.5606 ± 0 (n=1) | 0.586 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B4 | 1 | True | 0.6501 ± 0 (n=1) | 0.5928 ± 0 (n=1) | 0.657 ± 0 (n=1) | 0.5641 ± 0 (n=1) | 0.5928 ± 0 (n=1) | 0 ± 0 (n=1) |

## Systems by configuration (repeats pooled)

| configuration | runs | trace consistent | throughput_fps | latency_p50_ms | latency_p95_ms | latency_p99_ms | cpu_utilization | online_steady_rss_mib | pipeline_peak_mib | classifier_mib | training_peak_mib | train_fit_s | workload_build_s | retrieval_mib | labels_consumed | drift_alarms | monitor_ms_per_batch | alarm_rate | null_check_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0 | 3 | True | 1.939e+04 ± 6.5e+02 (n=3) | 3.878 ± 0.11 (n=3) | 7.646 ± 0.39 (n=3) | — | 0.4939 ± 0.0053 (n=3) | 224.9 ± 0.19 (n=3) | 230.4 ± 0.25 (n=3) | 10.08 ± 0 (n=3) | 224.3 ± 0 (n=3) | 0.2166 ± 0 (n=3) | — | n/a | 0 ± 0 (n=3) | n/a | n/a | n/a | n/a |
| arm=B1 | 2 | True | 7087 ± 1.4e+02 (n=2) | 11.08 ± 0.22 (n=2) | 24.62 ± 0.21 (n=2) | — | 0.495 ± 0.0061 (n=2) | 225.9 ± 0.31 (n=2) | 230.5 ± 0.64 (n=2) | 10.08 ± 0 (n=2) | 224.3 ± 0 (n=2) | 0.2166 ± 0 (n=2) | — | n/a | 0 ± 0 (n=2) | 5 ± 0 (n=2) | 7.159 ± 0.36 (n=2) | 0.119 ± 0 (n=2) | 0.03 ± 0 (n=2) |
| arm=B2r | 1 | True | 1737 ± 0 (n=1) | 11.32 ± 0 (n=1) | 24.8 ± 0 (n=1) | — | 0.4987 ± 0 (n=1) | 243 ± 0 (n=1) | 255.4 ± 0 (n=1) | 10.08 ± 0 (n=1) | 224.3 ± 0 (n=1) | 0.2166 ± 0 (n=1) | — | n/a | 135 ± 0 (n=1) | 5 ± 0 (n=1) | 7.348 ± 0 (n=1) | 0.119 ± 0 (n=1) | 0.03 ± 0 (n=1) |
| arm=B3 | 1 | True | 1743 ± 0 (n=1) | 11.23 ± 0 (n=1) | 26.16 ± 0 (n=1) | — | 0.4977 ± 0 (n=1) | 246.4 ± 0 (n=1) | 256.3 ± 0 (n=1) | 10.08 ± 0 (n=1) | 224.3 ± 0 (n=1) | 0.2166 ± 0 (n=1) | — | n/a | 55 ± 0 (n=1) | 5 ± 0 (n=1) | 7.367 ± 0 (n=1) | 0.119 ± 0 (n=1) | 0.03 ± 0 (n=1) |
| arm=B4 | 1 | True | 6843 ± 0 (n=1) | 11.6 ± 0 (n=1) | 27.2 ± 0 (n=1) | — | 0.4949 ± 0 (n=1) | 232.8 ± 0 (n=1) | 232.8 ± 0 (n=1) | 10.08 ± 0 (n=1) | 224.3 ± 0 (n=1) | 0.2166 ± 0 (n=1) | — | n/a | 0 ± 0 (n=1) | 5 ± 0 (n=1) | 7.151 ± 0 (n=1) | 0.119 ± 0 (n=1) | 0.03 ± 0 (n=1) |

## Across seeds (repeats and seeds pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share | throughput_fps | pipeline_peak_mib |
|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0 | 3 | True | 0.6501 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0.657 ± 0 (n=3) | 0.5641 ± 0 (n=3) | 0.5928 ± 0 (n=3) | 0 ± 0 (n=3) | 1.939e+04 ± 6.5e+02 (n=3) | 230.4 ± 0.25 (n=3) |
| arm=B1 | 2 | True | 0.6501 ± 0 (n=2) | 0.5928 ± 0 (n=2) | 0.657 ± 0 (n=2) | 0.5641 ± 0 (n=2) | 0.5928 ± 0 (n=2) | 0 ± 0 (n=2) | 7087 ± 1.4e+02 (n=2) | 230.5 ± 0.64 (n=2) |
| arm=B2r | 1 | True | 0.6532 ± 0 (n=1) | 0.5968 ± 0 (n=1) | 0.6619 ± 0 (n=1) | 0.5671 ± 0 (n=1) | 0.5968 ± 0 (n=1) | 0 ± 0 (n=1) | 1737 ± 0 (n=1) | 255.4 ± 0 (n=1) |
| arm=B3 | 1 | True | 0.6465 ± 0 (n=1) | 0.586 ± 0 (n=1) | 0.644 ± 0 (n=1) | 0.5606 ± 0 (n=1) | 0.586 ± 0 (n=1) | 0 ± 0 (n=1) | 1743 ± 0 (n=1) | 256.3 ± 0 (n=1) |
| arm=B4 | 1 | True | 0.6501 ± 0 (n=1) | 0.5928 ± 0 (n=1) | 0.657 ± 0 (n=1) | 0.5641 ± 0 (n=1) | 0.5928 ± 0 (n=1) | 0 ± 0 (n=1) | 6843 ± 0 (n=1) | 232.8 ± 0 (n=1) |

## Per-component online critical path (P7, mean over repeats)

| configuration | read | infer | sink | monitor | labels | update | other |
|---|---|---|---|---|---|---|---|
| arm=B0 | 0.1117 s (61.8%) | 0.06292 s (34.8%) | 0.001219 s (0.7%) | 8.461e-06 s (0.0%) | 8.285e-05 s (0.0%) | — | 0.00474 s (2.6%) |
| arm=B1 | 0.1438 s (29.1%) | 0.06652 s (13.5%) | 0.006686 s (1.4%) | 0.2649 s (53.6%) | 0.0001189 s (0.0%) | — | 0.01198 s (2.4%) |
| arm=B2r | 0.1287 s (6.4%) | 0.06624 s (3.3%) | 0.001555 s (0.1%) | 0.2719 s (13.5%) | 0.004241 s (0.2%) | 1.535 s (76.2%) | 0.006833 s (0.3%) |
| arm=B3 | 0.144 s (7.2%) | 0.06815 s (3.4%) | 0.001577 s (0.1%) | 0.2726 s (13.6%) | 0.004448 s (0.2%) | 1.511 s (75.2%) | 0.007088 s (0.4%) |
| arm=B4 | 0.1248 s (24.4%) | 0.07844 s (15.3%) | 0.001571 s (0.3%) | 0.2646 s (51.7%) | 0.004377 s (0.9%) | 0.02103 s (4.1%) | 0.01673 s (3.3%) |

## Throughput, memory and accuracy trade-offs (per run)

| cell | arm | flows/s | pipeline peak MiB | classifier MiB | macro-F1 | fit s |
|---|---|---|---|---|---|---|
| B0-7ede70af618c | B0 | 2.004e+04 | 230.1 | 10.08 | 0.5928 | 0.2166 |
| B0-4cf78b51629c | B0 | 1.875e+04 | 230.6 | 10.08 | 0.5928 | 0.2166 |
| B1-c4ba56c4bbd4 | B1 | 6988 | 230 | 10.08 | 0.5928 | 0.2166 |
| B1-159378810f7c | B1 | 7186 | 230.9 | 10.08 | 0.5928 | 0.2166 |
| B3-9b337484351c | B3 | 1743 | 256.3 | 10.08 | 0.586 | 0.2166 |
| B2r-e05431e6b2bf | B2r | 1737 | 255.4 | 10.08 | 0.5968 | 0.2166 |
| B4-4fcb901577b8 | B4 | 6843 | 232.8 | 10.08 | 0.5928 | 0.2166 |
| B0-7ede70af618c | B0 | 1.938e+04 | 230.4 | 10.08 | 0.5928 | 0.2166 |

## Ingestion and offline preprocessing (per run)

| cell | strategy | workload build s (offline) | artifact MiB | load s | preload s | replay read s | read share | read flows/s | bytes read MiB | end-to-end s | process peak MiB | cgroup peak MiB (incl. page cache) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0-7ede70af618c | materialized_stream |  | 2.372 | 0.03103 | 0 | 0.1297 | 0.6693 | 3.084e+04 | 0.8848 | 0.2279 | 230.1 |  |
| B0-4cf78b51629c | materialized_stream |  | 2.372 | 0.03197 | 0 | 0.1363 | 0.5949 | 2.935e+04 | 0.8848 | 0.2556 | 230.6 |  |
| B1-c4ba56c4bbd4 | materialized_stream |  | 2.372 | 0.04313 | 0 | 0.1573 | 0.2824 | 2.544e+04 | 0.8848 | 0.6041 | 230 |  |
| B1-159378810f7c | materialized_stream |  | 2.372 | 0.04057 | 0 | 0.162 | 0.3 | 2.47e+04 | 0.8848 | 0.5947 | 230.9 |  |
| B3-9b337484351c | materialized_stream |  | 2.372 | 0.07296 | 0 | 0.1596 | 0.0717 | 2.506e+04 | 0.8848 | 2.151 | 256.3 |  |
| B2r-e05431e6b2bf | materialized_stream |  | 2.372 | 0.06647 | 0 | 0.1444 | 0.06385 | 2.77e+04 | 0.8848 | 2.15 | 255.4 |  |
| B4-4fcb901577b8 | materialized_stream |  | 2.372 | 0.06425 | 0 | 0.1405 | 0.2439 | 2.846e+04 | 0.8848 | 0.6452 | 232.8 |  |
| B0-7ede70af618c | materialized_stream |  | 2.372 | 0.03358 | 0 | 0.1199 | 0.5927 | 3.335e+04 | 0.8848 | 0.2365 | 230.4 |  |

## Correctness: prediction traces by workload, model and adaptation

Runs sharing a workload, a model and an adaptation identity (frozen for B0 / B0L / B1) must produce one trace digest, whatever the repeat, ingestion strategy, memory cap or executor (more than one digest is a correctness failure).

| workload | model | adaptation | distinct digests | digests |
|---|---|---|---|---|
| 3f522bc25ccc | 3b891e8e5bbf | 43009bfb586a | 1 | 0638a45479aa: 1 runs |
| 3f522bc25ccc | 3b891e8e5bbf | d941cfb44066 | 1 | ce8d1e9969b0: 1 runs |
| 3f522bc25ccc | 3b891e8e5bbf | e8cf09633389 | 1 | 5eb075babaac: 1 runs |
| 3f522bc25ccc | 3b891e8e5bbf | frozen | 1 | 0638a45479aa: 5 runs |
