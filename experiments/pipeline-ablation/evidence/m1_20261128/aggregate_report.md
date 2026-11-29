# Aggregate report

26 run records (26 complete and verified); 0 failed, refused, incomplete or invalid entries (see failures.md). `n/a` = not applicable to the arm, `—` = unavailable.

## Quality by configuration (repeats pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share |
|---|---|---|---|---|---|---|---|---|
| arm=B0, execution.memory_budget_mib=1024, model.params.max_leaf_nodes=2048 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=1024, model.params.max_leaf_nodes=512 | 1 | True | 0.7105 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0.7391 ± 0 (n=1) | 0.5912 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=192, model.params.max_leaf_nodes=2048 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=192, model.params.max_leaf_nodes=512 | 1 | True | 0.7105 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0.7391 ± 0 (n=1) | 0.5912 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=384, model.params.max_leaf_nodes=2048 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=384, model.params.max_leaf_nodes=512 | 1 | True | 0.7105 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0.7391 ± 0 (n=1) | 0.5912 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B0, model.seed=42, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 2 | True | 0.7795 ± 0 (n=2) | 0.7255 ± 0 (n=2) | 0.8139 ± 0 (n=2) | 0.6891 ± 0 (n=2) | 0.7255 ± 0 (n=2) | 0 ± 0 (n=2) |
| arm=B0, model.seed=42, workload.spec=configs/workloads/cesnet-s1f0-100k.yaml | 2 | True | 0.6757 ± 0 (n=2) | 0.6325 ± 0 (n=2) | 0.7645 ± 0 (n=2) | 0.5868 ± 0 (n=2) | 0.6641 ± 0 (n=2) | 0.00015 ± 0 (n=2) |
| arm=B0, model.seed=43, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 2 | True | 0.7801 ± 0 (n=2) | 0.7155 ± 0 (n=2) | 0.8132 ± 0 (n=2) | 0.6793 ± 0 (n=2) | 0.7155 ± 0 (n=2) | 0 ± 0 (n=2) |
| arm=B0, model.seed=43, workload.spec=configs/workloads/cesnet-s1f0-100k.yaml | 2 | True | 0.6781 ± 0 (n=2) | 0.6343 ± 0 (n=2) | 0.7574 ± 0 (n=2) | 0.5914 ± 0 (n=2) | 0.6661 ± 0 (n=2) | 0.00015 ± 0 (n=2) |
| arm=B0, run.ingestion.strategy=materialized_memory | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0, run.ingestion.strategy=materialized_stream | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0, run.ingestion.strategy=raw_memory | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0, run.ingestion.strategy=raw_stream | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |

## Systems by configuration (repeats pooled)

| configuration | runs | trace consistent | throughput_fps | latency_p50_ms | latency_p95_ms | latency_p99_ms | cpu_utilization | online_steady_rss_mib | pipeline_peak_mib | classifier_mib | training_peak_mib | train_fit_s | workload_build_s | retrieval_mib | labels_consumed | drift_alarms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0, execution.memory_budget_mib=1024, model.params.max_leaf_nodes=2048 | 1 | True | 8.404e+04 ± 0 (n=1) | 5.585 ± 0 (n=1) | 6.806 ± 0 (n=1) | — | 0.1682 ± 0 (n=1) | 227.8 ± 0 (n=1) | 228.1 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0, execution.memory_budget_mib=1024, model.params.max_leaf_nodes=512 | 1 | True | 8.396e+04 ± 0 (n=1) | 5.594 ± 0 (n=1) | 6.231 ± 0 (n=1) | — | 0.1687 ± 0 (n=1) | 207.7 ± 0 (n=1) | 208 ± 0 (n=1) | 4.539 ± 0 (n=1) | 275.3 ± 0 (n=1) | 1.773 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0, execution.memory_budget_mib=192, model.params.max_leaf_nodes=2048 | 1 | True | 8.378e+04 ± 0 (n=1) | 5.749 ± 0 (n=1) | 6.367 ± 0 (n=1) | — | 0.1679 ± 0 (n=1) | 186.3 ± 0 (n=1) | 186.6 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0, execution.memory_budget_mib=192, model.params.max_leaf_nodes=512 | 1 | True | 9.872e+04 ± 0 (n=1) | 4.872 ± 0 (n=1) | 5.262 ± 0 (n=1) | — | 0.168 ± 0 (n=1) | 183.2 ± 0 (n=1) | 184.6 ± 0 (n=1) | 4.539 ± 0 (n=1) | 275.3 ± 0 (n=1) | 1.773 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0, execution.memory_budget_mib=384, model.params.max_leaf_nodes=2048 | 1 | True | 8.569e+04 ± 0 (n=1) | 5.622 ± 0 (n=1) | 6.094 ± 0 (n=1) | — | 0.1679 ± 0 (n=1) | 227.8 ± 0 (n=1) | 228.2 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0, execution.memory_budget_mib=384, model.params.max_leaf_nodes=512 | 1 | True | 1.002e+05 ± 0 (n=1) | 4.796 ± 0 (n=1) | 5.157 ± 0 (n=1) | — | 0.1678 ± 0 (n=1) | 207.6 ± 0 (n=1) | 208 ± 0 (n=1) | 4.539 ± 0 (n=1) | 275.3 ± 0 (n=1) | 1.773 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 0 ± 0 (n=1) | n/a |
| arm=B0, model.seed=42, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 2 | True | 8.199e+04 ± 4.2e+02 (n=2) | 5.163 ± 0.13 (n=2) | 9.032 ± 0.12 (n=2) | — | 0.1259 ± 0.0018 (n=2) | 238.4 ± 2.1 (n=2) | 239.4 ± 2.3 (n=2) | 18.13 ± 0 (n=2) | 302.4 ± 0 (n=2) | 2.15 ± 0 (n=2) | 58.01 ± 0 (n=2) | n/a | 0 ± 0 (n=2) | n/a |
| arm=B0, model.seed=42, workload.spec=configs/workloads/cesnet-s1f0-100k.yaml | 2 | True | 8.505e+04 ± 6.3e+02 (n=2) | 4.968 ± 0.0097 (n=2) | 8.793 ± 0.032 (n=2) | — | 0.1255 ± 0.00078 (n=2) | 236.9 ± 7.1 (n=2) | 238.1 ± 7.2 (n=2) | 17.51 ± 0 (n=2) | 308.7 ± 0 (n=2) | 2.119 ± 0 (n=2) | 56.28 ± 0 (n=2) | n/a | 0 ± 0 (n=2) | n/a |
| arm=B0, model.seed=43, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 2 | True | 8.296e+04 ± 2e+03 (n=2) | 5.056 ± 0.049 (n=2) | 8.696 ± 0.061 (n=2) | — | 0.1249 ± 0.0016 (n=2) | 237.8 ± 2.8 (n=2) | 239.4 ± 2 (n=2) | 18.13 ± 0 (n=2) | 312 ± 0 (n=2) | 2.182 ± 0 (n=2) | 58.01 ± 0 (n=2) | n/a | 0 ± 0 (n=2) | n/a |
| arm=B0, model.seed=43, workload.spec=configs/workloads/cesnet-s1f0-100k.yaml | 2 | True | 7.677e+04 ± 1.2e+04 (n=2) | 5.544 ± 0.78 (n=2) | 9.993 ± 2 (n=2) | — | 0.123 ± 0.0022 (n=2) | 236.6 ± 7 (n=2) | 237.8 ± 7.1 (n=2) | 17.51 ± 0 (n=2) | 302 ± 0 (n=2) | 2.271 ± 0 (n=2) | 56.28 ± 0 (n=2) | n/a | 0 ± 0 (n=2) | n/a |
| arm=B0, run.ingestion.strategy=materialized_memory | 3 | True | 1.667e+05 ± 3.4e+03 (n=3) | 2.882 ± 0.027 (n=3) | 3.264 ± 0.18 (n=3) | — | 0.168 ± 0.00064 (n=3) | 238 ± 0.0078 (n=3) | 238.2 ± 0.0045 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |
| arm=B0, run.ingestion.strategy=materialized_stream | 3 | True | 8.623e+04 ± 2.9e+03 (n=3) | 5.566 ± 0.16 (n=3) | 6.023 ± 0.23 (n=3) | — | 0.1681 ± 0.00025 (n=3) | 227.7 ± 0.051 (n=3) | 228.1 ± 0.042 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |
| arm=B0, run.ingestion.strategy=raw_memory | 3 | True | 1.678e+05 ± 6.2e+02 (n=3) | 2.874 ± 0.024 (n=3) | 3.271 ± 0.12 (n=3) | — | 0.1678 ± 0.00036 (n=3) | 242.7 ± 0.02 (n=3) | 242.8 ± 0.015 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |
| arm=B0, run.ingestion.strategy=raw_stream | 3 | True | 8911 ± 2.2e+02 (n=3) | 52.58 ± 1.5 (n=3) | 80.79 ± 4 (n=3) | — | 0.1225 ± 0.0015 (n=3) | 229.9 ± 1 (n=3) | 230.5 ± 1.3 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a |

## Across seeds (repeats and seeds pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share | throughput_fps | pipeline_peak_mib |
|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0, execution.memory_budget_mib=1024, model.params.max_leaf_nodes=2048 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) | 8.404e+04 ± 0 (n=1) | 228.1 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=1024, model.params.max_leaf_nodes=512 | 1 | True | 0.7105 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0.7391 ± 0 (n=1) | 0.5912 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0 ± 0 (n=1) | 8.396e+04 ± 0 (n=1) | 208 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=192, model.params.max_leaf_nodes=2048 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) | 8.378e+04 ± 0 (n=1) | 186.6 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=192, model.params.max_leaf_nodes=512 | 1 | True | 0.7105 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0.7391 ± 0 (n=1) | 0.5912 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0 ± 0 (n=1) | 9.872e+04 ± 0 (n=1) | 184.6 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=384, model.params.max_leaf_nodes=2048 | 1 | True | 0.7795 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6868 ± 0 (n=1) | 0.7243 ± 0 (n=1) | 0 ± 0 (n=1) | 8.569e+04 ± 0 (n=1) | 228.2 ± 0 (n=1) |
| arm=B0, execution.memory_budget_mib=384, model.params.max_leaf_nodes=512 | 1 | True | 0.7105 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0.7391 ± 0 (n=1) | 0.5912 ± 0 (n=1) | 0.6278 ± 0 (n=1) | 0 ± 0 (n=1) | 1.002e+05 ± 0 (n=1) | 208 ± 0 (n=1) |
| arm=B0, run.ingestion.strategy=materialized_memory | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.667e+05 ± 3.4e+03 (n=3) | 238.2 ± 0.0045 (n=3) |
| arm=B0, run.ingestion.strategy=materialized_stream | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 8.623e+04 ± 2.9e+03 (n=3) | 228.1 ± 0.042 (n=3) |
| arm=B0, run.ingestion.strategy=raw_memory | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.678e+05 ± 6.2e+02 (n=3) | 242.8 ± 0.015 (n=3) |
| arm=B0, run.ingestion.strategy=raw_stream | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 8911 ± 2.2e+02 (n=3) | 230.5 ± 1.3 (n=3) |
| arm=B0, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 4 | n/a (different models) | 0.7798 ± 0.00038 (n=4) | 0.7205 ± 0.0058 (n=4) | 0.8135 ± 0.00044 (n=4) | 0.6842 ± 0.0057 (n=4) | 0.7205 ± 0.0058 (n=4) | 0 ± 0 (n=4) | 8.248e+04 ± 1.3e+03 (n=4) | 239.4 ± 1.8 (n=4) |
| arm=B0, workload.spec=configs/workloads/cesnet-s1f0-100k.yaml | 4 | n/a (different models) | 0.6769 ± 0.0014 (n=4) | 0.6334 ± 0.0011 (n=4) | 0.761 ± 0.0041 (n=4) | 0.5891 ± 0.0027 (n=4) | 0.6651 ± 0.0011 (n=4) | 0.00015 ± 0 (n=4) | 8.091e+04 ± 8.2e+03 (n=4) | 237.9 ± 5.8 (n=4) |

## Per-component online critical path (P7, mean over repeats)

| configuration | read | infer | sink | other |
|---|---|---|---|---|
| arm=B0, execution.memory_budget_mib=1024, model.params.max_leaf_nodes=2048 | 0.2041 s (45.8%) | 0.2378 s (53.3%) | 0.00397 s (0.9%) | 0.0003048 s (0.1%) |
| arm=B0, execution.memory_budget_mib=1024, model.params.max_leaf_nodes=512 | 0.2334 s (52.3%) | 0.208 s (46.6%) | 0.004873 s (1.1%) | 0.0002992 s (0.1%) |
| arm=B0, execution.memory_budget_mib=192, model.params.max_leaf_nodes=2048 | 0.2017 s (45.1%) | 0.2415 s (53.9%) | 0.004087 s (0.9%) | 0.000298 s (0.1%) |
| arm=B0, execution.memory_budget_mib=192, model.params.max_leaf_nodes=512 | 0.1996 s (52.5%) | 0.1761 s (46.4%) | 0.003907 s (1.0%) | 0.0002678 s (0.1%) |
| arm=B0, execution.memory_budget_mib=384, model.params.max_leaf_nodes=2048 | 0.2002 s (45.8%) | 0.2333 s (53.3%) | 0.003831 s (0.9%) | 0.0002653 s (0.1%) |
| arm=B0, execution.memory_budget_mib=384, model.params.max_leaf_nodes=512 | 0.1963 s (52.4%) | 0.1739 s (46.5%) | 0.003769 s (1.0%) | 0.0002613 s (0.1%) |
| arm=B0, model.seed=42, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 0.2038 s (44.6%) | 0.2444 s (53.4%) | 0.0051 s (1.1%) | 0.004022 s (0.9%) |
| arm=B0, model.seed=42, workload.spec=configs/workloads/cesnet-s1f0-100k.yaml | 0.1863 s (42.2%) | 0.2436 s (55.3%) | 0.007041 s (1.6%) | 0.003972 s (0.9%) |
| arm=B0, model.seed=43, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 0.1983 s (43.9%) | 0.2412 s (53.3%) | 0.00872 s (1.9%) | 0.003958 s (0.9%) |
| arm=B0, model.seed=43, workload.spec=configs/workloads/cesnet-s1f0-100k.yaml | 0.2101 s (42.5%) | 0.2736 s (55.4%) | 0.006778 s (1.4%) | 0.003569 s (0.7%) |
| arm=B0, run.ingestion.strategy=materialized_memory | 9.781e-05 s (0.0%) | 0.2202 s (97.9%) | 0.004062 s (1.8%) | 0.0005643 s (0.3%) |
| arm=B0, run.ingestion.strategy=materialized_stream | 0.2018 s (46.4%) | 0.229 s (52.6%) | 0.00416 s (1.0%) | 0.0002826 s (0.1%) |
| arm=B0, run.ingestion.strategy=raw_memory | 0.0001116 s (0.0%) | 0.2191 s (98.0%) | 0.003973 s (1.8%) | 0.0002871 s (0.1%) |
| arm=B0, run.ingestion.strategy=raw_stream | 3.901 s (92.7%) | 0.3015 s (7.2%) | 0.007477 s (0.2%) | 0.0003763 s (0.0%) |

## Throughput, memory and accuracy trade-offs (per run)

| cell | arm | flows/s | pipeline peak MiB | classifier MiB | macro-F1 | fit s |
|---|---|---|---|---|---|---|
| B0-36be2b97168e | B0 | 8.229e+04 | 237.7 | 18.13 | 0.7255 | 2.15 |
| B0-87f3530db7fd | B0 | 8.461e+04 | 243.2 | 17.51 | 0.6325 | 2.119 |
| B0-9dbed0e01118 | B0 | 6.861e+04 | 242.8 | 17.51 | 0.6343 | 2.271 |
| B0-a9f6b023a360 | B0 | 8.439e+04 | 240.8 | 18.13 | 0.7155 | 2.182 |
| B0-ad5ad6ebe3a7 | B0 | 8.494e+04 | 232.7 | 17.51 | 0.6343 | 2.271 |
| B0-c1fff61f4648 | B0 | 8.17e+04 | 241 | 18.13 | 0.7255 | 2.15 |
| B0-cf2ecb48a805 | B0 | 8.55e+04 | 233 | 17.51 | 0.6325 | 2.119 |
| B0-cf99727243fc | B0 | 8.152e+04 | 238 | 18.13 | 0.7155 | 2.182 |
| B0-07ebfb495152 | B0 | 1.684e+05 | 242.9 | 18.13 | 0.7243 | 2.248 |
| B0-0e4dca7ac902 | B0 | 8753 | 229.8 | 18.13 | 0.7243 | 2.248 |
| B0-3cf83494df53 | B0 | 1.702e+05 | 238.2 | 18.13 | 0.7243 | 2.248 |
| B0-50c5386e03c2 | B0 | 1.672e+05 | 242.8 | 18.13 | 0.7243 | 2.248 |
| B0-6b1a0fc5e5e4 | B0 | 8.919e+04 | 228.1 | 18.13 | 0.7243 | 2.248 |
| B0-794069424c7d | B0 | 1.679e+05 | 242.9 | 18.13 | 0.7243 | 2.248 |
| B0-877ea0465a8e | B0 | 9163 | 229.8 | 18.13 | 0.7243 | 2.248 |
| B0-931c8a8499f4 | B0 | 8.619e+04 | 228.1 | 18.13 | 0.7243 | 2.248 |
| B0-a581877510bb | B0 | 1.664e+05 | 238.2 | 18.13 | 0.7243 | 2.248 |
| B0-ba25d07283db | B0 | 8.331e+04 | 228 | 18.13 | 0.7243 | 2.248 |
| B0-f292eca5c093 | B0 | 8817 | 232 | 18.13 | 0.7243 | 2.248 |
| B0-f7f5760ac7b9 | B0 | 1.635e+05 | 238.2 | 18.13 | 0.7243 | 2.248 |
| B0-0528543849ee | B0 | 8.396e+04 | 208 | 4.539 | 0.6278 | 1.773 |
| B0-36652aa44bc6 | B0 | 8.569e+04 | 228.2 | 18.13 | 0.7243 | 2.248 |
| B0-67d5aca28b29 | B0 | 8.404e+04 | 228.1 | 18.13 | 0.7243 | 2.248 |
| B0-c113b643d873 | B0 | 8.378e+04 | 186.6 | 18.13 | 0.7243 | 2.248 |
| B0-c27073e218cc | B0 | 1.002e+05 | 208 | 4.539 | 0.6278 | 1.773 |
| B0-f0d58f62854a | B0 | 9.872e+04 | 184.6 | 4.539 | 0.6278 | 1.773 |

## Scaling over execution.memory_budget_mib

| execution.memory_budget_mib | runs | flows/s | pipeline peak MiB | classifier MiB | macro-F1 | fit s |
|---|---|---|---|---|---|---|
| 192 | 2 | 9.125e+04 | 185.6 | 11.34 | 0.676 | 2.01 |
| 384 | 2 | 9.294e+04 | 218.1 | 11.34 | 0.676 | 2.01 |
| 1024 | 2 | 8.4e+04 | 218.1 | 11.34 | 0.676 | 2.01 |

## Scaling over model.params.max_leaf_nodes

| model.params.max_leaf_nodes | runs | flows/s | pipeline peak MiB | classifier MiB | macro-F1 | fit s |
|---|---|---|---|---|---|---|
| 512 | 3 | 9.429e+04 | 200.2 | 4.539 | 0.6278 | 1.773 |
| 2048 | 3 | 8.45e+04 | 214.3 | 18.13 | 0.7243 | 2.248 |

## Ingestion and offline preprocessing (per run)

| cell | strategy | workload build s (offline) | artifact MiB | load s | preload s | replay read s | read share | read flows/s | bytes read MiB | end-to-end s | process peak MiB | cgroup peak MiB (incl. page cache) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0-36be2b97168e | materialized_stream | 58.01 | 11.61 | 0.05059 | 0 | 0.2044 | 0.4153 | 1.957e+05 | 5.528 | 0.543 | 237.7 |  |
| B0-87f3530db7fd | materialized_stream | 56.28 | 11.51 | 0.04654 | 0 | 0.1953 | 0.4072 | 2.048e+05 | 5.496 | 0.5256 | 243.2 |  |
| B0-9dbed0e01118 | materialized_stream | 56.28 | 11.51 | 0.04955 | 0 | 0.2407 | 0.4159 | 1.662e+05 | 5.496 | 0.6349 | 242.8 |  |
| B0-a9f6b023a360 | materialized_stream | 58.01 | 11.61 | 0.05847 | 0 | 0.22 | 0.4595 | 1.818e+05 | 5.528 | 0.5447 | 240.8 |  |
| B0-ad5ad6ebe3a7 | materialized_stream | 56.28 | 11.51 | 0.04929 | 0 | 0.2053 | 0.4369 | 1.948e+05 | 5.496 | 0.5279 | 232.7 |  |
| B0-c1fff61f4648 | materialized_stream | 58.01 | 11.61 | 0.04778 | 0 | 0.2337 | 0.4759 | 1.712e+05 | 5.528 | 0.5435 | 241 |  |
| B0-cf2ecb48a805 | materialized_stream | 56.28 | 11.51 | 0.0458 | 0 | 0.2072 | 0.4379 | 1.931e+05 | 5.496 | 0.5206 | 233 |  |
| B0-cf99727243fc | materialized_stream | 58.01 | 11.61 | 0.04795 | 0 | 0.2049 | 0.4185 | 1.952e+05 | 5.528 | 0.5461 | 238 |  |
| B0-07ebfb495152 | raw_memory | 61.13 | 11.61 | 6.502 | 4.166 | 0.0001235 | 0.000497 | 3.238e+08 |  | 6.751 | 242.9 | 1563 |
| B0-0e4dca7ac902 | raw_stream | 61.13 | 11.61 | 1.894 | 0 | 4.291 | 0.928 | 9323 |  | 6.516 | 229.8 | 1563 |
| B0-3cf83494df53 | materialized_memory | 61.13 | 11.61 | 0.2702 | 0.2064 | 0.0001043 | 0.0004266 | 3.834e+08 | 5.528 | 0.5085 | 238.2 | 344.5 |
| B0-50c5386e03c2 | raw_memory | 61.13 | 11.61 | 6.402 | 4.136 | 0.0001218 | 0.0004855 | 3.283e+08 |  | 6.649 | 242.8 | 1559 |
| B0-6b1a0fc5e5e4 | materialized_stream | 61.13 | 11.61 | 0.07156 | 0 | 0.2107 | 0.4636 | 1.899e+05 | 5.528 | 0.5264 | 228.1 | 334 |
| B0-794069424c7d | raw_memory | 61.13 | 11.61 | 9.779 | 6.802 | 0.000134 | 0.0005161 | 2.984e+08 |  | 10.05 | 242.9 | 1529 |
| B0-877ea0465a8e | raw_stream | 61.13 | 11.61 | 2.239 | 0 | 4.054 | 0.9248 | 9867 |  | 6.627 | 229.8 | 1563 |
| B0-931c8a8499f4 | materialized_stream | 61.13 | 11.61 | 0.072 | 0 | 0.2164 | 0.4606 | 1.849e+05 | 5.528 | 0.5418 | 228.1 | 334.1 |
| B0-a581877510bb | materialized_memory | 61.13 | 11.61 | 0.2669 | 0.2034 | 0.0001115 | 0.0004453 | 3.589e+08 | 5.528 | 0.5113 | 238.2 | 344.4 |
| B0-ba25d07283db | materialized_stream | 61.13 | 11.61 | 0.08286 | 0 | 0.2271 | 0.4664 | 1.761e+05 | 5.528 | 0.5701 | 228 | 333.9 |
| B0-f292eca5c093 | raw_stream | 61.13 | 11.61 | 3.257 | 0 | 4.26 | 0.9267 | 9390 |  | 7.861 | 232 | 1538 |
| B0-f7f5760ac7b9 | materialized_memory | 61.13 | 11.61 | 0.3465 | 0.2551 | 0.0001112 | 0.0004322 | 3.598e+08 | 5.528 | 0.5975 | 238.2 | 344.6 |
| B0-0528543849ee | materialized_stream | 61.13 | 11.61 | 0.04307 | 0 | 0.2531 | 0.5226 | 1.581e+05 | 5.528 | 0.5268 | 208 | 300.3 |
| B0-36652aa44bc6 | materialized_stream | 61.13 | 11.61 | 0.0694 | 0 | 0.2174 | 0.4576 | 1.84e+05 | 5.528 | 0.5435 | 228.2 | 334 |
| B0-67d5aca28b29 | materialized_stream | 61.13 | 11.61 | 0.0741 | 0 | 0.2214 | 0.4575 | 1.806e+05 | 5.528 | 0.5569 | 228.1 | 333.8 |
| B0-c113b643d873 | materialized_stream | 61.13 | 11.61 | 0.0828 | 0 | 0.2213 | 0.4507 | 1.808e+05 | 5.528 | 0.5717 | 186.6 | 192 |
| B0-c27073e218cc | materialized_stream | 61.13 | 11.61 | 0.037 | 0 | 0.2136 | 0.5245 | 1.873e+05 | 5.528 | 0.4441 | 208 | 300.2 |
| B0-f0d58f62854a | materialized_stream | 61.13 | 11.61 | 0.04355 | 0 | 0.2219 | 0.5253 | 1.802e+05 | 5.528 | 0.4654 | 184.6 | 192 |

## Correctness: prediction traces by workload and model

Runs sharing a workload and a model must produce one trace digest, whatever the repeat, ingestion strategy or executor (more than one digest is a correctness failure).

| workload | model | distinct digests | digests |
|---|---|---|---|
| 165ae9a97eba | 1573ab4d4ef4 | 1 | 71221415125e: 15 runs |
| 165ae9a97eba | 1f6b3f761147 | 1 | b096e77802fe: 2 runs |
| 165ae9a97eba | a3574596b658 | 1 | 54ad8b5ecb18: 3 runs |
| 165ae9a97eba | b0daf5f1d4b5 | 1 | e0b067f09b8d: 2 runs |
| ca30e7914b4e | dbd4f76618de | 1 | e99da7189151: 2 runs |
| ca30e7914b4e | f3b85ca788dd | 1 | cbb960190061: 2 runs |
