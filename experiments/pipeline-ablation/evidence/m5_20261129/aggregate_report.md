# Aggregate report

102 run records (102 complete and verified); 0 failed, refused, incomplete or invalid entries (see failures.md). `n/a` = not applicable to the arm, `—` = unavailable.

## Quality by configuration (repeats pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share |
|---|---|---|---|---|---|---|---|---|
| arm=B0, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B0 | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1 | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B2 | 3 | True | 0.7755 ± 0 (n=3) | 0.7201 ± 0 (n=3) | 0.8094 ± 0 (n=3) | 0.6836 ± 0 (n=3) | 0.7201 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B2r | 3 | True | 0.7761 ± 0 (n=3) | 0.7178 ± 0 (n=3) | 0.8127 ± 0 (n=3) | 0.6803 ± 0 (n=3) | 0.7178 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 1 | True | 0.7772 ± 0 (n=1) | 0.7181 ± 0 (n=1) | 0.8113 ± 0 (n=1) | 0.6809 ± 0 (n=1) | 0.7181 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-train160k.yaml | 1 | True | 0.8002 ± 0 (n=1) | 0.7407 ± 0 (n=1) | 0.8327 ± 0 (n=1) | 0.7039 ± 0 (n=1) | 0.7407 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-train400k.yaml | 1 | True | 0.8052 ± 0 (n=1) | 0.7473 ± 0 (n=1) | 0.8377 ± 0 (n=1) | 0.7131 ± 0 (n=1) | 0.7473 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B3 | 1 | True | 0.775 ± 0 (n=1) | 0.7183 ± 0 (n=1) | 0.812 ± 0 (n=1) | 0.6809 ± 0 (n=1) | 0.7183 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B3 | 3 | True | 0.775 ± 0 (n=3) | 0.7183 ± 0 (n=3) | 0.812 ± 0 (n=3) | 0.6809 ± 0 (n=3) | 0.7183 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 1 | True | 0.7795 ± 0 (n=1) | 0.7224 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6846 ± 0 (n=1) | 0.7224 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-train160k.yaml | 1 | True | 0.7991 ± 0 (n=1) | 0.7396 ± 0 (n=1) | 0.829 ± 0 (n=1) | 0.7019 ± 0 (n=1) | 0.7396 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-train400k.yaml | 1 | True | 0.8034 ± 0 (n=1) | 0.749 ± 0 (n=1) | 0.8397 ± 0 (n=1) | 0.7136 ± 0 (n=1) | 0.749 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B4 | 1 | True | 0.7789 ± 0 (n=1) | 0.7208 ± 0 (n=1) | 0.8163 ± 0 (n=1) | 0.6832 ± 0 (n=1) | 0.7208 ± 0 (n=1) | 0 ± 0 (n=1) |
| arm=B4u | 1 | True | 0.777 ± 0 (n=1) | 0.7152 ± 0 (n=1) | 0.8143 ± 0 (n=1) | 0.6769 ± 0 (n=1) | 0.7152 ± 0 (n=1) | 0 ± 0 (n=1) |

## Systems by configuration (repeats pooled)

| configuration | runs | trace consistent | throughput_fps | latency_p50_ms | latency_p95_ms | latency_p99_ms | cpu_utilization | online_steady_rss_mib | pipeline_peak_mib | classifier_mib | training_peak_mib | train_fit_s | workload_build_s | retrieval_mib | labels_consumed | drift_alarms | monitor_ms_per_batch | alarm_rate | null_check_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 6.57e+04 ± 6.4e+03 (n=3) | 6.98 ± 0.96 (n=3) | 10.32 ± 0.19 (n=3) | — | 0.1669 ± 0.0008 (n=3) | 299 ± 0.059 (n=3) | 301 ± 0.024 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a | n/a | n/a | n/a |
| arm=B0, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 1.639e+05 ± 1.7e+04 (n=3) | 29.23 ± 3.7 (n=3) | 36.17 ± 6.5 (n=3) | — | 0.1667 ± 0.001 (n=3) | 244.2 ± 0.23 (n=3) | 246.8 ± 0.33 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a | n/a | n/a | n/a |
| arm=B0 | 3 | True | 5.256e+04 ± 7.3e+03 (n=3) | 8.577 ± 1.2 (n=3) | 12.15 ± 3.1 (n=3) | — | 0.1696 ± 0.00085 (n=3) | 228.1 ± 0.022 (n=3) | 228.4 ± 0.016 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | n/a | n/a | n/a | n/a |
| arm=B1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 3.241e+04 ± 3.5e+03 (n=3) | 14.41 ± 1.5 (n=3) | 19.99 ± 4.9 (n=3) | — | 0.167 ± 0.00046 (n=3) | 299.9 ± 0.0098 (n=3) | 302.3 ± 0.016 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | 300 ± 0 (n=3) | 8.569 ± 1 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 8.902e+04 ± 1.3e+04 (n=3) | 54.8 ± 7.3 (n=3) | 66.21 ± 24 (n=3) | — | 0.1662 ± 0.00089 (n=3) | 244.7 ± 0.22 (n=3) | 247.1 ± 0.32 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | 82 ± 0 (n=3) | 24.19 ± 4.1 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1 | 3 | True | 2.699e+04 ± 1.1e+04 (n=3) | 17.05 ± 5.7 (n=3) | 34.13 ± 28 (n=3) | — | 0.1643 ± 0.01 (n=3) | 228.7 ± 0.016 (n=3) | 229 ± 0.024 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 0 ± 0 (n=3) | 38 ± 0 (n=3) | 10.42 ± 4.4 (n=3) | 0.4524 ± 0 (n=3) | 0.045 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 3.029e+04 ± 9.5e+02 (n=3) | 15.89 ± 0.23 (n=3) | 18.79 ± 2.3 (n=3) | — | 0.1136 ± 0.0011 (n=3) | 447.7 ± 0.24 (n=3) | 299 ± 0.027 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 10.13 ± 0.22 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 1.031e+05 ± 2.2e+03 (n=3) | 46.76 ± 0.47 (n=3) | 48.91 ± 1.1 (n=3) | — | 0.1188 ± 0.001 (n=3) | 390.1 ± 0.74 (n=3) | 225.5 ± 0.12 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 18.22 ± 0.26 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 3.365e+04 ± 3.9e+03 (n=3) | 13.89 ± 0.73 (n=3) | 18.42 ± 5.5 (n=3) | — | 0.1352 ± 0.00049 (n=3) | 613.9 ± 21 (n=3) | 298.9 ± 0.069 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 8.121 ± 1 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 1.152e+05 ± 5.7e+03 (n=3) | 41.33 ± 1.1 (n=3) | 45.59 ± 4 (n=3) | — | 0.1382 ± 0.00091 (n=3) | 549.6 ± 11 (n=3) | 225.5 ± 0.14 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 12.57 ± 0.78 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 3.387e+04 ± 1.8e+03 (n=3) | 13.75 ± 0.68 (n=3) | 18.3 ± 1.4 (n=3) | — | 0.1477 ± 0.0014 (n=3) | 965.5 ± 6.9 (n=3) | 298.8 ± 0.093 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 7.411 ± 0.34 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 1.214e+05 ± 1.1e+04 (n=3) | 38.59 ± 1.8 (n=3) | 46.67 ± 8.6 (n=3) | — | 0.1495 ± 0.0023 (n=3) | 848 ± 25 (n=3) | 225.5 ± 0.084 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 9.944 ± 1.2 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 3.334e+04 ± 7.5e+02 (n=3) | 14.45 ± 0.22 (n=3) | 16.52 ± 0.83 (n=3) | — | 0.1664 ± 0.00023 (n=3) | 326.2 ± 0.21 (n=3) | 349.9 ± 0.015 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 8.619 ± 0.25 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=bins, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 1.059e+05 ± 3.9e+03 (n=3) | 45.08 ± 0.88 (n=3) | 52.66 ± 9.4 (n=3) | — | 0.1655 ± 0.0013 (n=3) | 269.5 ± 0.58 (n=3) | 292 ± 0.12 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 16.97 ± 0.71 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 1.472e+04 ± 2.3e+02 (n=3) | 32.94 ± 0.35 (n=3) | 35.41 ± 1.1 (n=3) | — | 0.05987 ± 0.0013 (n=3) | 426.4 ± 0.029 (n=3) | 298.9 ± 0.11 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 27.33 ± 0.27 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 6.255e+04 ± 7.7e+02 (n=3) | 76.66 ± 0.3 (n=3) | 80.66 ± 2.8 (n=3) | — | 0.0758 ± 0.00053 (n=3) | 369.8 ± 0.049 (n=3) | 225.5 ± 0.059 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 47.86 ± 0.6 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 1.865e+04 ± 3e+03 (n=3) | 24.39 ± 3 (n=3) | 37.2 ± 12 (n=3) | — | 0.08811 ± 0.0015 (n=3) | 580.2 ± 4.4 (n=3) | 298.9 ± 0.15 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 19.4 ± 2.9 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 8.243e+04 ± 4.4e+03 (n=3) | 57.9 ± 2.6 (n=3) | 63.6 ± 6 (n=3) | — | 0.1055 ± 0.0007 (n=3) | 526 ± 0.91 (n=3) | 225.5 ± 0.059 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 28.67 ± 1.3 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 1.962e+04 ± 9.9e+02 (n=3) | 23.87 ± 0.65 (n=3) | 33.17 ± 6.4 (n=3) | — | 0.1092 ± 0.0018 (n=3) | 852.4 ± 20 (n=3) | 298.8 ± 0.15 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 16.9 ± 0.86 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 6.63e+04 ± 2e+04 (n=3) | 65.41 ± 8.4 (n=3) | 141.8 ± 1.2e+02 (n=3) | — | 0.1283 ± 0.0077 (n=3) | 803.3 ± 6.7 (n=3) | 225.3 ± 0.075 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 32.84 ± 11 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 1.495e+04 ± 3.4e+02 (n=3) | 31.92 ± 0.19 (n=3) | 39.38 ± 6.4 (n=3) | — | 0.1674 ± 0.00017 (n=3) | 304.6 ± 0.024 (n=3) | 307 ± 0.0081 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 26.77 ± 0.51 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=memory, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 6.518e+04 ± 1.5e+03 (n=3) | 73.37 ± 0.55 (n=3) | 82.76 ± 13 (n=3) | — | 0.1658 ± 0.00065 (n=3) | 246.1 ± 0.024 (n=3) | 248.9 ± 0.015 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 44.68 ± 1.1 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 1.243e+04 ± 2.4e+02 (n=3) | 38 ± 0.55 (n=3) | 48.15 ± 4.3 (n=3) | — | 0.05307 ± 0.00045 (n=3) | 433.9 ± 0.12 (n=3) | 300.9 ± 0.11 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 33.19 ± 0.81 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 5.562e+04 ± 6.8e+02 (n=3) | 85.88 ± 0.25 (n=3) | 93.4 ± 6.5 (n=3) | — | 0.06608 ± 0.00036 (n=3) | 377.6 ± 0.12 (n=3) | 225.6 ± 0.11 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 57.05 ± 0.73 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 1.661e+04 ± 2.6e+03 (n=3) | 28.81 ± 5.6 (n=3) | 40.41 ± 11 (n=3) | — | 0.07874 ± 0.001 (n=3) | 593.2 ± 3.7 (n=3) | 300.9 ± 0.13 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 22.79 ± 3.9 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 7.397e+04 ± 6.8e+03 (n=3) | 63.59 ± 5.3 (n=3) | 81.24 ± 17 (n=3) | — | 0.09306 ± 0.00065 (n=3) | 544 ± 0.59 (n=3) | 225.5 ± 0.25 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 34.78 ± 3.7 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 2.002e+04 ± 4.7e+03 (n=3) | 23.83 ± 4.6 (n=3) | 35.68 ± 13 (n=3) | — | 0.1012 ± 0.0015 (n=3) | 897.1 ± 32 (n=3) | 300.9 ± 0.14 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.177 ± 0 (n=3) | 135 ± 0 (n=3) | n/a | — | 300 ± 0 (n=3) | 17.53 ± 3.9 (n=3) | 0.3736 ± 0 (n=3) | 0.03 ± 0 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 7.062e+04 ± 5.6e+03 (n=3) | 63.65 ± 5.1 (n=3) | 105.7 ± 24 (n=3) | — | 0.1145 ± 0.001 (n=3) | 866.2 ± 14 (n=3) | 225.6 ± 0.067 (n=3) | 18.13 ± 0 (n=3) | 282.6 ± 0 (n=3) | 3.373 ± 0 (n=3) | 78.12 ± 0 (n=3) | n/a | — | 82 ± 0 (n=3) | 30.33 ± 3.1 (n=3) | 0.9647 ± 0 (n=3) | 0 ± 0 (n=3) |
| arm=B2 | 3 | True | 1686 ± 2.1e+02 (n=3) | 14.65 ± 0.72 (n=3) | 3242 ± 2e+02 (n=3) | — | 0.1731 ± 0.002 (n=3) | 357.3 ± 0.88 (n=3) | 381.5 ± 1.4 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 1675 ± 0 (n=3) | 37 ± 0 (n=3) | 8.76 ± 1.5 (n=3) | 0.4405 ± 0 (n=3) | 0.045 ± 0 (n=3) |
| arm=B2r | 3 | True | 2663 ± 1.1e+02 (n=3) | 13.85 ± 0.39 (n=3) | 319.1 ± 0.98 (n=3) | — | 0.1712 ± 0.00047 (n=3) | 356.4 ± 0.035 (n=3) | 382 ± 0.026 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 1725 ± 0 (n=3) | 37 ± 0 (n=3) | 7.606 ± 0.2 (n=3) | 0.4405 ± 0 (n=3) | 0.045 ± 0 (n=3) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 1 | True | 3446 ± 0 (n=1) | 13.22 ± 0 (n=1) | 15.14 ± 0 (n=1) | — | 0.1681 ± 0 (n=1) | 338.5 ± 0 (n=1) | 371.8 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.6 ± 0 (n=1) | 2.219 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 450 ± 0 (n=1) | 42 ± 0 (n=1) | 7.424 ± 0 (n=1) | 0.5 ± 0 (n=1) | 0.045 ± 0 (n=1) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-train160k.yaml | 1 | True | 1201 ± 0 (n=1) | 13.67 ± 0 (n=1) | 15.52 ± 0 (n=1) | — | 0.1687 ± 0 (n=1) | 599.2 ± 0 (n=1) | 617.9 ± 0 (n=1) | 18.13 ± 0 (n=1) | 513.6 ± 0 (n=1) | 8.439 ± 0 (n=1) | 60.52 ± 0 (n=1) | n/a | 700 ± 0 (n=1) | 34 ± 0 (n=1) | 7.529 ± 0 (n=1) | 0.4048 ± 0 (n=1) | 0.045 ± 0 (n=1) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-train400k.yaml | 1 | True | 156.4 ± 0 (n=1) | 13.79 ± 0 (n=1) | 2.376e+04 ± 0 (n=1) | — | 0.1687 ± 0 (n=1) | 1054 ± 0 (n=1) | 1069 ± 0 (n=1) | 18.13 ± 0 (n=1) | 836.3 ± 0 (n=1) | 21.06 ± 0 (n=1) | 70.76 ± 0 (n=1) | n/a | 1850 ± 0 (n=1) | 38 ± 0 (n=1) | 7.582 ± 0 (n=1) | 0.4524 ± 0 (n=1) | 0.08 ± 0 (n=1) |
| arm=B3 | 1 | True | 2317 ± 0 (n=1) | 14.35 ± 0 (n=1) | 347.9 ± 0 (n=1) | — | 0.1732 ± 0 (n=1) | 350.3 ± 0 (n=1) | 380.7 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 1700 ± 0 (n=1) | 37 ± 0 (n=1) | 10.29 ± 0 (n=1) | 0.4405 ± 0 (n=1) | 0.045 ± 0 (n=1) |
| arm=B3 | 3 | True | 2180 ± 5.3e+02 (n=3) | 15.24 ± 1.4 (n=3) | 394.8 ± 80 (n=3) | — | 0.1742 ± 0.0028 (n=3) | 348.9 ± 6.8 (n=3) | 379.3 ± 2.4 (n=3) | 18.13 ± 0 (n=3) | 282.3 ± 0 (n=3) | 2.248 ± 0 (n=3) | 61.13 ± 0 (n=3) | n/a | 1700 ± 0 (n=3) | 37 ± 0 (n=3) | 11.22 ± 3.5 (n=3) | 0.4405 ± 0 (n=3) | 0.045 ± 0 (n=3) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 1 | True | 1521 ± 0 (n=1) | 14.58 ± 0 (n=1) | 2508 ± 0 (n=1) | — | 0.1685 ± 0 (n=1) | 329.4 ± 0 (n=1) | 374.4 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.6 ± 0 (n=1) | 2.219 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 1397 ± 0 (n=1) | 38 ± 0 (n=1) | 7.717 ± 0 (n=1) | 0.4524 ± 0 (n=1) | 0.045 ± 0 (n=1) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-train160k.yaml | 1 | True | 446.6 ± 0 (n=1) | 14.05 ± 0 (n=1) | 8944 ± 0 (n=1) | — | 0.1679 ± 0 (n=1) | 620.9 ± 0 (n=1) | 632.8 ± 0 (n=1) | 18.13 ± 0 (n=1) | 513.6 ± 0 (n=1) | 8.439 ± 0 (n=1) | 60.52 ± 0 (n=1) | n/a | 1397 ± 0 (n=1) | 39 ± 0 (n=1) | 7.615 ± 0 (n=1) | 0.4643 ± 0 (n=1) | 0.045 ± 0 (n=1) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-train400k.yaml | 1 | True | 182 ± 0 (n=1) | 13.94 ± 0 (n=1) | 2.283e+04 ± 0 (n=1) | — | 0.1681 ± 0 (n=1) | 1063 ± 0 (n=1) | 1078 ± 0 (n=1) | 18.13 ± 0 (n=1) | 836.3 ± 0 (n=1) | 21.06 ± 0 (n=1) | 70.76 ± 0 (n=1) | n/a | 1397 ± 0 (n=1) | 40 ± 0 (n=1) | 7.535 ± 0 (n=1) | 0.4762 ± 0 (n=1) | 0.08 ± 0 (n=1) |
| arm=B4 | 1 | True | 718.3 ± 0 (n=1) | 13.84 ± 0 (n=1) | 2972 ± 0 (n=1) | — | 0.1748 ± 0 (n=1) | 351.7 ± 0 (n=1) | 364.1 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 1265 ± 0 (n=1) | 41 ± 0 (n=1) | 7.739 ± 0 (n=1) | 0.4881 ± 0 (n=1) | 0.045 ± 0 (n=1) |
| arm=B4u | 1 | True | 2684 ± 0 (n=1) | 13.6 ± 0 (n=1) | 319 ± 0 (n=1) | — | 0.1712 ± 0 (n=1) | 356.2 ± 0 (n=1) | 381.6 ± 0 (n=1) | 18.13 ± 0 (n=1) | 282.3 ± 0 (n=1) | 2.248 ± 0 (n=1) | 61.13 ± 0 (n=1) | n/a | 1175 ± 0 (n=1) | 41 ± 0 (n=1) | 7.776 ± 0 (n=1) | 0.4881 ± 0 (n=1) | 0.045 ± 0 (n=1) |

## Across seeds (repeats and seeds pooled)

| configuration | runs | trace consistent | accuracy | macro_f1 | macro_precision | macro_recall | known_macro_f1 | novel_share | throughput_fps | pipeline_peak_mib |
|---|---|---|---|---|---|---|---|---|---|---|
| arm=B0, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 6.57e+04 ± 6.4e+03 (n=3) | 301 ± 0.024 (n=3) |
| arm=B0, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.639e+05 ± 1.7e+04 (n=3) | 246.8 ± 0.33 (n=3) |
| arm=B0 | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 5.256e+04 ± 7.3e+03 (n=3) | 228.4 ± 0.016 (n=3) |
| arm=B1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 3.241e+04 ± 3.5e+03 (n=3) | 302.3 ± 0.016 (n=3) |
| arm=B1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 8.902e+04 ± 1.3e+04 (n=3) | 247.1 ± 0.32 (n=3) |
| arm=B1 | 3 | True | 0.7795 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8173 ± 0 (n=3) | 0.6868 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 2.699e+04 ± 1.1e+04 (n=3) | 229 ± 0.024 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 3.029e+04 ± 9.5e+02 (n=3) | 299 ± 0.027 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.031e+05 ± 2.2e+03 (n=3) | 225.5 ± 0.12 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 3.365e+04 ± 3.9e+03 (n=3) | 298.9 ± 0.069 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.152e+05 ± 5.7e+03 (n=3) | 225.5 ± 0.14 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 3.387e+04 ± 1.8e+03 (n=3) | 298.8 ± 0.093 (n=3) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.214e+05 ± 1.1e+04 (n=3) | 225.5 ± 0.084 (n=3) |
| arm=B1m, psi_aggregation.source=bins, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 3.334e+04 ± 7.5e+02 (n=3) | 349.9 ± 0.015 (n=3) |
| arm=B1m, psi_aggregation.source=bins, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.059e+05 ± 3.9e+03 (n=3) | 292 ± 0.12 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.472e+04 ± 2.3e+02 (n=3) | 298.9 ± 0.11 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 6.255e+04 ± 7.7e+02 (n=3) | 225.5 ± 0.059 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.865e+04 ± 3e+03 (n=3) | 298.9 ± 0.15 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 8.243e+04 ± 4.4e+03 (n=3) | 225.5 ± 0.059 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.962e+04 ± 9.9e+02 (n=3) | 298.8 ± 0.15 (n=3) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 6.63e+04 ± 2e+04 (n=3) | 225.3 ± 0.075 (n=3) |
| arm=B1m, psi_aggregation.source=memory, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.495e+04 ± 3.4e+02 (n=3) | 307 ± 0.0081 (n=3) |
| arm=B1m, psi_aggregation.source=memory, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 6.518e+04 ± 1.5e+03 (n=3) | 248.9 ± 0.015 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.243e+04 ± 2.4e+02 (n=3) | 300.9 ± 0.11 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 5.562e+04 ± 6.8e+02 (n=3) | 225.6 ± 0.11 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 1.661e+04 ± 2.6e+03 (n=3) | 300.9 ± 0.13 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 7.397e+04 ± 6.8e+03 (n=3) | 225.5 ± 0.25 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 2.002e+04 ± 4.7e+03 (n=3) | 300.9 ± 0.14 (n=3) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 3 | True | 0.7807 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0.8638 ± 0 (n=3) | 0.6866 ± 0 (n=3) | 0.7243 ± 0 (n=3) | 0 ± 0 (n=3) | 7.062e+04 ± 5.6e+03 (n=3) | 225.6 ± 0.067 (n=3) |
| arm=B2 | 3 | True | 0.7755 ± 0 (n=3) | 0.7201 ± 0 (n=3) | 0.8094 ± 0 (n=3) | 0.6836 ± 0 (n=3) | 0.7201 ± 0 (n=3) | 0 ± 0 (n=3) | 1686 ± 2.1e+02 (n=3) | 381.5 ± 1.4 (n=3) |
| arm=B2r | 3 | True | 0.7761 ± 0 (n=3) | 0.7178 ± 0 (n=3) | 0.8127 ± 0 (n=3) | 0.6803 ± 0 (n=3) | 0.7178 ± 0 (n=3) | 0 ± 0 (n=3) | 2663 ± 1.1e+02 (n=3) | 382 ± 0.026 (n=3) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 1 | True | 0.7772 ± 0 (n=1) | 0.7181 ± 0 (n=1) | 0.8113 ± 0 (n=1) | 0.6809 ± 0 (n=1) | 0.7181 ± 0 (n=1) | 0 ± 0 (n=1) | 3446 ± 0 (n=1) | 371.8 ± 0 (n=1) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-train160k.yaml | 1 | True | 0.8002 ± 0 (n=1) | 0.7407 ± 0 (n=1) | 0.8327 ± 0 (n=1) | 0.7039 ± 0 (n=1) | 0.7407 ± 0 (n=1) | 0 ± 0 (n=1) | 1201 ± 0 (n=1) | 617.9 ± 0 (n=1) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-train400k.yaml | 1 | True | 0.8052 ± 0 (n=1) | 0.7473 ± 0 (n=1) | 0.8377 ± 0 (n=1) | 0.7131 ± 0 (n=1) | 0.7473 ± 0 (n=1) | 0 ± 0 (n=1) | 156.4 ± 0 (n=1) | 1069 ± 0 (n=1) |
| arm=B3 | 1 | True | 0.775 ± 0 (n=1) | 0.7183 ± 0 (n=1) | 0.812 ± 0 (n=1) | 0.6809 ± 0 (n=1) | 0.7183 ± 0 (n=1) | 0 ± 0 (n=1) | 2317 ± 0 (n=1) | 380.7 ± 0 (n=1) |
| arm=B3 | 3 | True | 0.775 ± 0 (n=3) | 0.7183 ± 0 (n=3) | 0.812 ± 0 (n=3) | 0.6809 ± 0 (n=3) | 0.7183 ± 0 (n=3) | 0 ± 0 (n=3) | 2180 ± 5.3e+02 (n=3) | 379.3 ± 2.4 (n=3) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 1 | True | 0.7795 ± 0 (n=1) | 0.7224 ± 0 (n=1) | 0.8173 ± 0 (n=1) | 0.6846 ± 0 (n=1) | 0.7224 ± 0 (n=1) | 0 ± 0 (n=1) | 1521 ± 0 (n=1) | 374.4 ± 0 (n=1) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-train160k.yaml | 1 | True | 0.7991 ± 0 (n=1) | 0.7396 ± 0 (n=1) | 0.829 ± 0 (n=1) | 0.7019 ± 0 (n=1) | 0.7396 ± 0 (n=1) | 0 ± 0 (n=1) | 446.6 ± 0 (n=1) | 632.8 ± 0 (n=1) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-train400k.yaml | 1 | True | 0.8034 ± 0 (n=1) | 0.749 ± 0 (n=1) | 0.8397 ± 0 (n=1) | 0.7136 ± 0 (n=1) | 0.749 ± 0 (n=1) | 0 ± 0 (n=1) | 182 ± 0 (n=1) | 1078 ± 0 (n=1) |
| arm=B4 | 1 | True | 0.7789 ± 0 (n=1) | 0.7208 ± 0 (n=1) | 0.8163 ± 0 (n=1) | 0.6832 ± 0 (n=1) | 0.7208 ± 0 (n=1) | 0 ± 0 (n=1) | 718.3 ± 0 (n=1) | 364.1 ± 0 (n=1) |
| arm=B4u | 1 | True | 0.777 ± 0 (n=1) | 0.7152 ± 0 (n=1) | 0.8143 ± 0 (n=1) | 0.6769 ± 0 (n=1) | 0.7152 ± 0 (n=1) | 0 ± 0 (n=1) | 2684 ± 0 (n=1) | 381.6 ± 0 (n=1) |

## Per-component online critical path (P7, mean over repeats)

| configuration | read | infer | sink | monitor | labels | update | other |
|---|---|---|---|---|---|---|---|
| arm=B0, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.682 s (44.1%) | 3.229 s (53.0%) | 0.04482 s (0.7%) | 0.000272 s (0.0%) | 0.002031 s (0.0%) | — | 0.1292 s (2.1%) |
| arm=B0, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.6183 s (26.8%) | 1.666 s (72.3%) | 0.007394 s (0.3%) | 3.414e-05 s (0.0%) | 0.0002332 s (0.0%) | — | 0.01313 s (0.6%) |
| arm=B0 | 0.318 s (44.0%) | 0.3842 s (53.1%) | 0.004493 s (0.6%) | 3.307e-05 s (0.0%) | 0.0002445 s (0.0%) | — | 0.01645 s (2.3%) |
| arm=B1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.376 s (19.2%) | 2.948 s (23.8%) | 0.03281 s (0.3%) | 6.838 s (55.3%) | 0.002113 s (0.0%) | — | 0.1703 s (1.4%) |
| arm=B1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.6304 s (14.7%) | 1.692 s (39.5%) | 0.008952 s (0.2%) | 1.935 s (45.2%) | 0.0002724 s (0.0%) | — | 0.01666 s (0.4%) |
| arm=B1 | 0.3011 s (18.7%) | 0.3825 s (23.7%) | 0.01136 s (0.7%) | 0.8229 s (51.1%) | 0.0002475 s (0.0%) | — | 0.0937 s (5.8%) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.274 s (17.3%) | 2.616 s (19.9%) | 0.0297 s (0.2%) | 8.084 s (61.6%) | 0.001746 s (0.0%) | — | 0.1253 s (1.0%) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.5834 s (16.0%) | 1.575 s (43.3%) | 0.008457 s (0.2%) | 1.458 s (40.1%) | 0.0002015 s (0.0%) | — | 0.0135 s (0.4%) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.426 s (20.3%) | 2.843 s (23.8%) | 0.03237 s (0.3%) | 6.481 s (54.3%) | 0.002274 s (0.0%) | — | 0.1406 s (1.2%) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.6154 s (18.9%) | 1.613 s (49.5%) | 0.009482 s (0.3%) | 1.006 s (30.9%) | 0.0002281 s (0.0%) | — | 0.01493 s (0.5%) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.552 s (21.7%) | 3.087 s (26.3%) | 0.03557 s (0.3%) | 5.914 s (50.3%) | 0.002067 s (0.0%) | — | 0.1666 s (1.4%) |
| arm=B1m, psi_aggregation.source=bins, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.6194 s (19.9%) | 1.667 s (53.7%) | 0.008574 s (0.3%) | 0.7955 s (25.6%) | 0.0002062 s (0.0%) | — | 0.01552 s (0.5%) |
| arm=B1m, psi_aggregation.source=bins, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.203 s (18.5%) | 2.683 s (22.5%) | 0.02477 s (0.2%) | 6.878 s (57.7%) | 0.001696 s (0.0%) | — | 0.1352 s (1.1%) |
| arm=B1m, psi_aggregation.source=bins, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.59 s (16.6%) | 1.576 s (44.4%) | 0.007444 s (0.2%) | 1.357 s (38.3%) | 0.0002128 s (0.0%) | — | 0.01499 s (0.4%) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.262 s (8.4%) | 2.768 s (10.2%) | 0.03127 s (0.1%) | 21.81 s (80.7%) | 0.001897 s (0.0%) | — | 0.1376 s (0.5%) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.5745 s (9.6%) | 1.571 s (26.2%) | 0.007296 s (0.1%) | 3.829 s (63.9%) | 0.0002196 s (0.0%) | — | 0.01429 s (0.2%) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.664 s (12.3%) | 3.235 s (14.9%) | 0.1109 s (0.5%) | 15.48 s (71.4%) | 0.002454 s (0.0%) | — | 0.1753 s (0.8%) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.6349 s (13.9%) | 1.602 s (35.2%) | 0.01084 s (0.2%) | 2.293 s (50.3%) | 0.0002282 s (0.0%) | — | 0.01631 s (0.4%) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.966 s (14.6%) | 3.586 s (17.7%) | 0.04285 s (0.2%) | 13.48 s (66.4%) | 0.002775 s (0.0%) | — | 0.2121 s (1.0%) |
| arm=B1m, psi_aggregation.source=memory, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.9266 s (15.3%) | 2.455 s (40.6%) | 0.01394 s (0.2%) | 2.627 s (43.4%) | 0.000628 s (0.0%) | — | 0.02832 s (0.5%) |
| arm=B1m, psi_aggregation.source=memory, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.271 s (8.5%) | 2.792 s (10.5%) | 0.02866 s (0.1%) | 21.36 s (80.3%) | 0.002006 s (0.0%) | — | 0.1422 s (0.5%) |
| arm=B1m, psi_aggregation.source=memory, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.5811 s (10.1%) | 1.578 s (27.4%) | 0.007345 s (0.1%) | 3.575 s (62.1%) | 0.0002119 s (0.0%) | — | 0.01413 s (0.2%) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.489 s (7.8%) | 2.84 s (8.9%) | 0.03536 s (0.1%) | 26.49 s (82.8%) | 0.002858 s (0.0%) | — | 0.1321 s (0.4%) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=1, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.587 s (8.7%) | 1.569 s (23.3%) | 0.007996 s (0.1%) | 4.564 s (67.7%) | 0.000217 s (0.0%) | — | 0.01406 s (0.2%) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.679 s (11.0%) | 3.265 s (13.4%) | 0.04034 s (0.2%) | 18.19 s (74.7%) | 0.002457 s (0.0%) | — | 0.1684 s (0.7%) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=2, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.6235 s (12.2%) | 1.667 s (32.7%) | 0.009476 s (0.2%) | 2.782 s (54.6%) | 0.0002403 s (0.0%) | — | 0.01602 s (0.3%) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b500.yaml | 2.826 s (13.8%) | 3.47 s (16.9%) | 0.04092 s (0.2%) | 13.99 s (68.2%) | 0.002535 s (0.0%) | — | 0.1925 s (0.9%) |
| arm=B1m, psi_aggregation.source=store, psi_aggregation.workers=4, workload.spec=configs/workloads/cesnet-s0-400k-b5000.yaml | 0.797 s (14.9%) | 2.065 s (38.7%) | 0.01116 s (0.2%) | 2.427 s (45.5%) | 0.0003249 s (0.0%) | — | 0.03338 s (0.6%) |
| arm=B2 | 0.2448 s (1.1%) | 0.2878 s (1.3%) | 0.004995 s (0.0%) | 0.6921 s (3.1%) | 0.01768 s (0.1%) | 21.25 s (94.4%) | 0.01679 s (0.1%) |
| arm=B2r | 0.223 s (1.6%) | 0.2638 s (1.9%) | 0.003965 s (0.0%) | 0.6009 s (4.3%) | 0.01023 s (0.1%) | 12.98 s (92.1%) | 0.01498 s (0.1%) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 0.2127 s (2.0%) | 0.2358 s (2.2%) | 0.002587 s (0.0%) | 0.5865 s (5.4%) | 0.009051 s (0.1%) | 9.823 s (90.3%) | 0.01209 s (0.1%) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-train160k.yaml | 0.2225 s (0.7%) | 0.24 s (0.8%) | 0.003751 s (0.0%) | 0.5948 s (1.9%) | 0.009525 s (0.0%) | 30.14 s (96.5%) | 0.01384 s (0.0%) |
| arm=B3, workload.spec=configs/workloads/cesnet-s0-train400k.yaml | 0.2216 s (0.1%) | 0.2494 s (0.1%) | 0.003797 s (0.0%) | 0.599 s (0.2%) | 0.01051 s (0.0%) | 238.7 s (99.5%) | 0.01829 s (0.0%) |
| arm=B3 | 0.2915 s (1.8%) | 0.3719 s (2.3%) | 0.005243 s (0.0%) | 0.8127 s (5.0%) | 0.01668 s (0.1%) | 14.66 s (90.6%) | 0.02334 s (0.1%) |
| arm=B3 | 0.3259 s (1.8%) | 0.433 s (2.4%) | 0.007928 s (0.0%) | 0.8864 s (4.9%) | 0.01645 s (0.1%) | 16.23 s (90.5%) | 0.02662 s (0.1%) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-100k.yaml | 0.2341 s (0.9%) | 0.2763 s (1.1%) | 0.004696 s (0.0%) | 0.6096 s (2.5%) | 0.01109 s (0.0%) | 23.51 s (95.3%) | 0.01467 s (0.1%) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-train160k.yaml | 0.2254 s (0.3%) | 0.259 s (0.3%) | 0.003232 s (0.0%) | 0.6016 s (0.7%) | 0.009841 s (0.0%) | 82.85 s (98.7%) | 0.01649 s (0.0%) |
| arm=B4, workload.spec=configs/workloads/cesnet-s0-train400k.yaml | 0.2307 s (0.1%) | 0.2552 s (0.1%) | 0.003853 s (0.0%) | 0.5953 s (0.3%) | 0.009419 s (0.0%) | 205 s (99.5%) | 0.01761 s (0.0%) |
| arm=B4 | 0.2488 s (0.5%) | 0.2588 s (0.5%) | 0.005999 s (0.0%) | 0.6114 s (1.2%) | 0.01078 s (0.0%) | 51.05 s (97.8%) | 0.01754 s (0.0%) |
| arm=B4u | 0.2168 s (1.6%) | 0.2518 s (1.8%) | 0.00384 s (0.0%) | 0.6143 s (4.4%) | 0.009968 s (0.1%) | 12.86 s (92.0%) | 0.01491 s (0.1%) |

## Throughput, memory and accuracy trade-offs (per run)

| cell | arm | flows/s | pipeline peak MiB | classifier MiB | macro-F1 | fit s |
|---|---|---|---|---|---|---|
| B0-35d926774379 | B0 | 1.791e+05 | 246.4 | 18.13 | 0.7243 | 3.373 |
| B0-3f505fd99d9e | B0 | 6.164e+04 | 301 | 18.13 | 0.7243 | 3.177 |
| B0-9c58a828b56f | B0 | 1.668e+05 | 247.1 | 18.13 | 0.7243 | 3.373 |
| B0-c8b66fe1a9bd | B0 | 1.458e+05 | 246.9 | 18.13 | 0.7243 | 3.373 |
| B0-cab345807cb5 | B0 | 6.237e+04 | 301 | 18.13 | 0.7243 | 3.177 |
| B0-d109490f0e97 | B0 | 7.308e+04 | 301 | 18.13 | 0.7243 | 3.177 |
| B1-12d024978f63 | B1 | 2.846e+04 | 302.4 | 18.13 | 0.7243 | 3.177 |
| B1-1b6e876dd6b8 | B1 | 7.358e+04 | 246.9 | 18.13 | 0.7243 | 3.373 |
| B1-2af7b6dbdc9c | B1 | 9.77e+04 | 247.5 | 18.13 | 0.7243 | 3.373 |
| B1-322d50b85074 | B1 | 3.524e+04 | 302.3 | 18.13 | 0.7243 | 3.177 |
| B1-aa208e22e9b4 | B1 | 3.353e+04 | 302.3 | 18.13 | 0.7243 | 3.177 |
| B1-f74645bb8a75 | B1 | 9.579e+04 | 246.9 | 18.13 | 0.7243 | 3.373 |
| B1m-007d3f96bd53 | B1m | 1.051e+05 | 292.1 | 18.13 | 0.7243 | 3.373 |
| B1m-10af9a6ecdb2 | B1m | 1.46e+04 | 307 | 18.13 | 0.7243 | 3.177 |
| B1m-11b101dc97c7 | B1m | 1.052e+05 | 225.3 | 18.13 | 0.7243 | 3.373 |
| B1m-16f9f7e3760c | B1m | 1.263e+04 | 301 | 18.13 | 0.7243 | 3.177 |
| B1m-1b17a1bbc758 | B1m | 5.598e+04 | 225.6 | 18.13 | 0.7243 | 3.373 |
| B1m-1d03a102e8ed | B1m | 1.528e+04 | 307 | 18.13 | 0.7243 | 3.177 |
| B1m-1e7eabee87b0 | B1m | 1.093e+05 | 225.3 | 18.13 | 0.7243 | 3.373 |
| B1m-2524d8821218 | B1m | 7.275e+04 | 225.7 | 18.13 | 0.7243 | 3.373 |
| B1m-271e1fad3fd2 | B1m | 2.934e+04 | 299 | 18.13 | 0.7243 | 3.177 |
| B1m-2a0e1e9bfcf9 | B1m | 1.752e+04 | 300.8 | 18.13 | 0.7243 | 3.177 |
| B1m-2b723216ab69 | B1m | 1.024e+05 | 291.9 | 18.13 | 0.7243 | 3.373 |
| B1m-2e17ae4350c7 | B1m | 1.251e+04 | 300.9 | 18.13 | 0.7243 | 3.177 |
| B1m-3470d24bcadf | B1m | 6.429e+04 | 225.6 | 18.13 | 0.7243 | 3.373 |
| B1m-36b242090fee | B1m | 1.032e+05 | 225.4 | 18.13 | 0.7243 | 3.373 |
| B1m-3eca9ea2be9f | B1m | 1.86e+04 | 301 | 18.13 | 0.7243 | 3.177 |
| B1m-4086bc774e3b | B1m | 1.216e+04 | 300.8 | 18.13 | 0.7243 | 3.177 |
| B1m-4373f1f7fab4 | B1m | 3.362e+04 | 349.9 | 18.13 | 0.7243 | 3.177 |
| B1m-4a3d864a7f43 | B1m | 1.58e+04 | 298.7 | 18.13 | 0.7243 | 3.177 |
| B1m-5140d742cc26 | B1m | 7.766e+04 | 225.5 | 18.13 | 0.7243 | 3.373 |
| B1m-514acdf65208 | B1m | 1.372e+04 | 301 | 18.13 | 0.7243 | 3.177 |
| B1m-5d51c40a5733 | B1m | 1.701e+04 | 300.8 | 18.13 | 0.7243 | 3.177 |
| B1m-6992c5e520c4 | B1m | 3.249e+04 | 349.9 | 18.13 | 0.7243 | 3.177 |
| B1m-6bee006e46c7 | B1m | 1.867e+04 | 298.8 | 18.13 | 0.7243 | 3.177 |
| B1m-7200b8e08758 | B1m | 3.341e+04 | 298.8 | 18.13 | 0.7243 | 3.177 |
| B1m-78b7a3647f21 | B1m | 1.447e+04 | 298.8 | 18.13 | 0.7243 | 3.177 |
| B1m-7c31174fe9f4 | B1m | 3.391e+04 | 349.9 | 18.13 | 0.7243 | 3.177 |
| B1m-7ceed048c1ed | B1m | 4.53e+04 | 225.4 | 18.13 | 0.7243 | 3.373 |
| B1m-7d3ec2dcdb00 | B1m | 3.587e+04 | 298.9 | 18.13 | 0.7243 | 3.177 |
| B1m-841631a55d2f | B1m | 1.113e+05 | 225.5 | 18.13 | 0.7243 | 3.373 |
| B1m-8485687c7a36 | B1m | 2.541e+04 | 301 | 18.13 | 0.7243 | 3.177 |
| B1m-881d66fa36ad | B1m | 3.125e+04 | 299 | 18.13 | 0.7243 | 3.177 |
| B1m-91584db339a1 | B1m | 1.199e+05 | 225.4 | 18.13 | 0.7243 | 3.373 |
| B1m-95d04606cf11 | B1m | 6.29e+04 | 225.4 | 18.13 | 0.7243 | 3.373 |
| B1m-96e64db60948 | B1m | 5.605e+04 | 225.7 | 18.13 | 0.7243 | 3.373 |
| B1m-977ad5cfd4d0 | B1m | 3.234e+04 | 298.7 | 18.13 | 0.7243 | 3.177 |
| B1m-9ac8d8a96743 | B1m | 1.844e+04 | 299 | 18.13 | 0.7243 | 3.177 |
| B1m-9eed40bd6cb5 | B1m | 1.009e+05 | 225.6 | 18.13 | 0.7243 | 3.373 |
| B1m-a6b4b5395f6d | B1m | 6.651e+04 | 248.9 | 18.13 | 0.7243 | 3.373 |
| B1m-a72baf1ebe0b | B1m | 8.625e+04 | 225.5 | 18.13 | 0.7243 | 3.373 |
| B1m-a977b655e40b | B1m | 6.869e+04 | 225.4 | 18.13 | 0.7243 | 3.373 |
| B1m-acda9896fa7f | B1m | 3.6e+04 | 299 | 18.13 | 0.7243 | 3.177 |
| B1m-aeb5df42ad1e | B1m | 1.477e+04 | 299 | 18.13 | 0.7243 | 3.177 |
| B1m-b83cacce7eb1 | B1m | 1.762e+04 | 300.8 | 18.13 | 0.7243 | 3.177 |
| B1m-c2bf9c8045d7 | B1m | 6.652e+04 | 225.2 | 18.13 | 0.7243 | 3.373 |
| B1m-c5301fa50906 | B1m | 6.552e+04 | 248.9 | 18.13 | 0.7243 | 3.373 |
| B1m-c97b7524cef7 | B1m | 8.492e+04 | 225.3 | 18.13 | 0.7243 | 3.373 |
| B1m-ca68c2289da9 | B1m | 1.955e+04 | 298.7 | 18.13 | 0.7243 | 3.177 |
| B1m-cb0a2863ca4c | B1m | 2.173e+04 | 299 | 18.13 | 0.7243 | 3.177 |
| B1m-cb7869a9fd8a | B1m | 1.157e+05 | 225.5 | 18.13 | 0.7243 | 3.373 |
| B1m-cf07d1d390ed | B1m | 7.482e+04 | 225.6 | 18.13 | 0.7243 | 3.373 |
| B1m-d56442ced9d2 | B1m | 8.338e+04 | 225.4 | 18.13 | 0.7243 | 3.373 |
| B1m-d64b65b93482 | B1m | 3.576e+04 | 298.9 | 18.13 | 0.7243 | 3.177 |
| B1m-e16dd3bef5e4 | B1m | 2.065e+04 | 299 | 18.13 | 0.7243 | 3.177 |
| B1m-e1b1be652bca | B1m | 3.029e+04 | 298.9 | 18.13 | 0.7243 | 3.177 |
| B1m-e292019a1b0f | B1m | 5.484e+04 | 225.4 | 18.13 | 0.7243 | 3.373 |
| B1m-e2c18f759fe1 | B1m | 7.568e+04 | 225.6 | 18.13 | 0.7243 | 3.373 |
| B1m-e462e5e35fd4 | B1m | 6.351e+04 | 248.9 | 18.13 | 0.7243 | 3.373 |
| B1m-e4ac3eaf8b25 | B1m | 2.92e+04 | 298.8 | 18.13 | 0.7243 | 3.177 |
| B1m-e501f8b8cee9 | B1m | 6.309e+04 | 225.5 | 18.13 | 0.7243 | 3.373 |
| B1m-e65374380146 | B1m | 1.497e+04 | 307 | 18.13 | 0.7243 | 3.177 |
| B1m-ec8fb89bce98 | B1m | 1.101e+05 | 291.9 | 18.13 | 0.7243 | 3.373 |
| B1m-eccf58703bca | B1m | 1.328e+05 | 225.6 | 18.13 | 0.7243 | 3.373 |
| B1m-f508f622ec06 | B1m | 7.971e+04 | 225.7 | 18.13 | 0.7243 | 3.373 |
| B1m-f65c7f2f35ba | B1m | 6.167e+04 | 225.5 | 18.13 | 0.7243 | 3.373 |
| B1m-f8e0a06ed457 | B1m | 1.492e+04 | 298.8 | 18.13 | 0.7243 | 3.177 |
| B1m-ffa03c413929 | B1m | 1.207e+05 | 225.6 | 18.13 | 0.7243 | 3.373 |
| B0-865a24bff172 | B0 | 4.42e+04 | 228.4 | 18.13 | 0.7243 | 2.248 |
| B0-e17b7a920b7a | B0 | 5.589e+04 | 228.4 | 18.13 | 0.7243 | 2.248 |
| B0-e44b8003e198 | B0 | 5.76e+04 | 228.4 | 18.13 | 0.7243 | 2.248 |
| B1-4d519f5cd634 | B1 | 3.123e+04 | 229 | 18.13 | 0.7243 | 2.248 |
| B1-75460e1725af | B1 | 3.512e+04 | 229 | 18.13 | 0.7243 | 2.248 |
| B1-ba879a0b00d3 | B1 | 1.461e+04 | 229 | 18.13 | 0.7243 | 2.248 |
| B2-1798d179e18e | B2 | 1440 | 382.2 | 18.13 | 0.7201 | 2.248 |
| B2-19ba9e8c52fc | B2 | 1839 | 382.4 | 18.13 | 0.7201 | 2.248 |
| B2-e04937af9196 | B2 | 1777 | 380 | 18.13 | 0.7201 | 2.248 |
| B2r-26bc3f67b607 | B2r | 2704 | 381.9 | 18.13 | 0.7178 | 2.248 |
| B2r-457e6e959098 | B2r | 2541 | 381.9 | 18.13 | 0.7178 | 2.248 |
| B2r-fae81166ef4f | B2r | 2744 | 382 | 18.13 | 0.7178 | 2.248 |
| B3-a82fa96b4234 | B3 | 1643 | 380.8 | 18.13 | 0.7183 | 2.248 |
| B3-aa0a2ef81f48 | B3 | 2192 | 376.6 | 18.13 | 0.7183 | 2.248 |
| B3-fb5beb8ef8b0 | B3 | 2706 | 380.6 | 18.13 | 0.7183 | 2.248 |
| B3-789d030de581 | B3 | 2317 | 380.7 | 18.13 | 0.7183 | 2.248 |
| B4-1c8397834c52 | B4 | 718.3 | 364.1 | 18.13 | 0.7208 | 2.248 |
| B4u-425227ce15b5 | B4u | 2684 | 381.6 | 18.13 | 0.7152 | 2.248 |
| B3-5138e8ce5341 | B3 | 3446 | 371.8 | 18.13 | 0.7181 | 2.219 |
| B3-9522d5f34e23 | B3 | 1201 | 617.9 | 18.13 | 0.7407 | 8.439 |
| B3-bff786fcbcfc | B3 | 156.4 | 1069 | 18.13 | 0.7473 | 21.06 |
| B4-03226e0c445f | B4 | 446.6 | 632.8 | 18.13 | 0.7396 | 8.439 |
| B4-495500e07423 | B4 | 182 | 1078 | 18.13 | 0.749 | 21.06 |
| B4-cb66a90a7e45 | B4 | 1521 | 374.4 | 18.13 | 0.7224 | 2.219 |

## Scaling over psi_aggregation.workers

| psi_aggregation.workers | runs | flows/s | pipeline peak MiB | classifier MiB | macro-F1 | fit s |
|---|---|---|---|---|---|---|
| 1 | 18 | 4.645e+04 | 262.5 | 18.13 | 0.7243 | 3.275 |
| 2 | 18 | 5.676e+04 | 262.5 | 18.13 | 0.7243 | 3.275 |
| 4 | 18 | 5.53e+04 | 262.5 | 18.13 | 0.7243 | 3.275 |

## Ingestion and offline preprocessing (per run)

| cell | strategy | workload build s (offline) | artifact MiB | load s | preload s | replay read s | read share | read flows/s | bytes read MiB | end-to-end s | process peak MiB | cgroup peak MiB (incl. page cache) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0-35d926774379 | materialized_stream | 78.12 | 52.15 | 0.07532 | 0 | 0.6155 | 0.2729 | 6.498e+05 | 44.3 | 2.317 | 246.4 | 393.3 |
| B0-3f505fd99d9e | materialized_stream | 135 | 74.75 | 0.24 | 0 | 2.822 | 0.4337 | 1.417e+05 | 54.89 | 6.743 | 301 | 471.1 |
| B0-9c58a828b56f | materialized_stream | 78.12 | 52.15 | 0.09637 | 0 | 0.6625 | 0.27 | 6.038e+05 | 44.3 | 2.535 | 247.1 | 394 |
| B0-c8b66fe1a9bd | materialized_stream | 78.12 | 52.15 | 0.09322 | 0 | 0.8001 | 0.263 | 4.999e+05 | 44.3 | 3.009 | 246.9 | 393.5 |
| B0-cab345807cb5 | materialized_stream | 135 | 74.75 | 0.2349 | 0 | 2.891 | 0.4429 | 1.384e+05 | 54.89 | 6.726 | 301 | 470.9 |
| B0-d109490f0e97 | materialized_stream | 135 | 74.75 | 0.2499 | 0 | 2.451 | 0.446 | 1.632e+05 | 54.89 | 5.739 | 301 | 471 |
| B1-12d024978f63 | materialized_stream | 135 | 74.75 | 0.2143 | 0 | 2.702 | 0.1919 | 1.48e+05 | 54.89 | 14.28 | 302.4 | 472.7 |
| B1-1b6e876dd6b8 | materialized_stream | 78.12 | 52.15 | 0.09654 | 0 | 0.8027 | 0.1489 | 4.983e+05 | 44.3 | 5.468 | 246.9 | 393.9 |
| B1-2af7b6dbdc9c | materialized_stream | 78.12 | 52.15 | 0.08006 | 0 | 0.605 | 0.1465 | 6.611e+05 | 44.3 | 4.183 | 247.5 | 394.6 |
| B1-322d50b85074 | materialized_stream | 135 | 74.75 | 0.1612 | 0 | 2.212 | 0.1946 | 1.808e+05 | 54.89 | 11.52 | 302.3 | 472.3 |
| B1-aa208e22e9b4 | materialized_stream | 135 | 74.75 | 0.1978 | 0 | 2.28 | 0.19 | 1.754e+05 | 54.89 | 12.21 | 302.3 | 472.6 |
| B1-f74645bb8a75 | materialized_stream | 78.12 | 52.15 | 0.0799 | 0 | 0.6121 | 0.1455 | 6.535e+05 | 44.3 | 4.262 | 246.9 | 394.3 |
| B1m-007d3f96bd53 | materialized_stream | 78.12 | 52.15 | 0.1735 | 0 | 0.6504 | 0.1656 | 6.15e+05 | 44.3 | 4.037 | 292.1 | 438 |
| B1m-10af9a6ecdb2 | materialized_stream | 135 | 74.75 | 0.2291 | 0 | 2.348 | 0.08556 | 1.704e+05 | 54.89 | 27.63 | 307 | 477.3 |
| B1m-11b101dc97c7 | materialized_stream | 78.12 | 52.15 | 1.693 | 0 | 0.611 | 0.1581 | 6.547e+05 | 44.3 | 5.505 | 225.3 | 535.2 |
| B1m-16f9f7e3760c | materialized_stream | 135 | 74.75 | 2.274 | 0 | 2.594 | 0.08121 | 1.542e+05 | 54.89 | 34.02 | 301 | 633.9 |
| B1m-1b17a1bbc758 | materialized_stream | 78.12 | 52.15 | 1.745 | 0 | 0.6249 | 0.08594 | 6.401e+05 | 44.3 | 8.925 | 225.6 | 515.1 |
| B1m-1d03a102e8ed | materialized_stream | 135 | 74.75 | 0.2337 | 0 | 2.208 | 0.08418 | 1.812e+05 | 54.89 | 26.41 | 307 | 477.6 |
| B1m-1e7eabee87b0 | materialized_stream | 78.12 | 52.15 | 1.85 | 0 | 0.7592 | 0.1898 | 5.269e+05 | 44.3 | 5.623 | 225.3 | 622.6 |
| B1m-2524d8821218 | materialized_stream | 78.12 | 52.15 | 3.056 | 0 | 0.8472 | 0.1495 | 4.721e+05 | 44.3 | 8.573 | 225.7 | 831.3 |
| B1m-271e1fad3fd2 | materialized_stream | 135 | 74.75 | 1.85 | 0 | 2.435 | 0.178 | 1.643e+05 | 54.89 | 15.5 | 299 | 616.1 |
| B1m-2a0e1e9bfcf9 | materialized_stream | 135 | 74.75 | 1.777 | 0 | 2.503 | 0.1093 | 1.598e+05 | 54.89 | 24.61 | 300.8 | 722.5 |
| B1m-2b723216ab69 | materialized_stream | 78.12 | 52.15 | 0.1519 | 0 | 0.6707 | 0.1714 | 5.964e+05 | 44.3 | 4.053 | 291.9 | 438 |
| B1m-2e17ae4350c7 | materialized_stream | 135 | 74.75 | 2.275 | 0 | 2.482 | 0.07709 | 1.612e+05 | 54.89 | 34.38 | 300.9 | 633.5 |
| B1m-3470d24bcadf | materialized_stream | 78.12 | 52.15 | 2.2 | 0 | 0.9225 | 0.1473 | 4.336e+05 | 44.3 | 8.329 | 225.6 | 830.4 |
| B1m-36b242090fee | materialized_stream | 78.12 | 52.15 | 1.726 | 0 | 0.6305 | 0.1601 | 6.344e+05 | 44.3 | 5.616 | 225.4 | 535.4 |
| B1m-3eca9ea2be9f | materialized_stream | 135 | 74.75 | 1.875 | 0 | 2.365 | 0.1094 | 1.692e+05 | 54.89 | 23.41 | 301 | 722.4 |
| B1m-4086bc774e3b | materialized_stream | 135 | 74.75 | 1.795 | 0 | 2.484 | 0.07527 | 1.611e+05 | 54.89 | 34.72 | 300.8 | 633.4 |
| B1m-4373f1f7fab4 | materialized_stream | 135 | 74.75 | 0.2344 | 0 | 2.215 | 0.186 | 1.806e+05 | 54.89 | 12.14 | 349.9 | 519 |
| B1m-4a3d864a7f43 | materialized_stream | 135 | 74.75 | 2.229 | 0 | 3.176 | 0.1246 | 1.259e+05 | 54.89 | 27.55 | 298.7 | 662.3 |
| B1m-5140d742cc26 | materialized_stream | 78.12 | 52.15 | 2.091 | 0 | 0.7586 | 0.1442 | 5.273e+05 | 44.3 | 7.254 | 225.5 | 583.6 |
| B1m-514acdf65208 | materialized_stream | 135 | 74.75 | 2 | 0 | 3.246 | 0.1111 | 1.232e+05 | 54.89 | 31.14 | 301 | 722.1 |
| B1m-5d51c40a5733 | materialized_stream | 135 | 74.75 | 2.076 | 0 | 3.154 | 0.1339 | 1.268e+05 | 54.89 | 25.56 | 300.8 | 903.4 |
| B1m-6992c5e520c4 | materialized_stream | 135 | 74.75 | 0.2357 | 0 | 2.251 | 0.1826 | 1.777e+05 | 54.89 | 12.55 | 349.9 | 519 |
| B1m-6bee006e46c7 | materialized_stream | 135 | 74.75 | 2.335 | 0 | 3.159 | 0.1471 | 1.266e+05 | 54.89 | 23.76 | 298.8 | 836.9 |
| B1m-7200b8e08758 | materialized_stream | 135 | 74.75 | 3.154 | 0 | 2.647 | 0.2188 | 1.511e+05 | 54.89 | 15.18 | 298.8 | 878.5 |
| B1m-78b7a3647f21 | materialized_stream | 135 | 74.75 | 1.85 | 0 | 2.357 | 0.08505 | 1.697e+05 | 54.89 | 29.52 | 298.8 | 575.1 |
| B1m-7c31174fe9f4 | materialized_stream | 135 | 74.75 | 0.344 | 0 | 2.195 | 0.1857 | 1.822e+05 | 54.89 | 12.15 | 349.9 | 518.7 |
| B1m-7ceed048c1ed | materialized_stream | 78.12 | 52.15 | 2.433 | 0 | 1.331 | 0.152 | 3.006e+05 | 44.3 | 11.05 | 225.4 | 758.5 |
| B1m-7d3ec2dcdb00 | materialized_stream | 135 | 74.75 | 2.787 | 0 | 2.435 | 0.2169 | 1.643e+05 | 54.89 | 13.98 | 298.9 | 878.1 |
| B1m-841631a55d2f | materialized_stream | 78.12 | 52.15 | 3.23 | 0 | 0.7459 | 0.2012 | 5.363e+05 | 44.3 | 6.869 | 225.5 | 796.9 |
| B1m-8485687c7a36 | materialized_stream | 135 | 74.75 | 2.205 | 0 | 2.28 | 0.1438 | 1.755e+05 | 54.89 | 17.99 | 301 | 903.4 |
| B1m-881d66fa36ad | materialized_stream | 135 | 74.75 | 1.778 | 0 | 2.17 | 0.169 | 1.843e+05 | 54.89 | 14.59 | 299 | 616.7 |
| B1m-91584db339a1 | materialized_stream | 78.12 | 52.15 | 2.248 | 0 | 0.69 | 0.1972 | 5.797e+05 | 44.3 | 5.647 | 225.4 | 796.2 |
| B1m-95d04606cf11 | materialized_stream | 78.12 | 52.15 | 1.681 | 0 | 0.611 | 0.09488 | 6.547e+05 | 44.3 | 8.047 | 225.4 | 495.8 |
| B1m-96e64db60948 | materialized_stream | 78.12 | 52.15 | 1.688 | 0 | 0.6388 | 0.08732 | 6.261e+05 | 44.3 | 9.045 | 225.7 | 515.1 |
| B1m-977ad5cfd4d0 | materialized_stream | 135 | 74.75 | 2.82 | 0 | 2.699 | 0.2157 | 1.482e+05 | 54.89 | 15.26 | 298.7 | 878.4 |
| B1m-9ac8d8a96743 | materialized_stream | 135 | 74.75 | 1.812 | 0 | 2.627 | 0.121 | 1.523e+05 | 54.89 | 23.5 | 299 | 662.4 |
| B1m-9eed40bd6cb5 | materialized_stream | 78.12 | 52.15 | 1.802 | 0 | 0.6511 | 0.1628 | 6.144e+05 | 44.3 | 5.767 | 225.6 | 535.5 |
| B1m-a6b4b5395f6d | materialized_stream | 78.12 | 52.15 | 0.143 | 0 | 0.6013 | 0.09864 | 6.652e+05 | 44.3 | 6.164 | 248.9 | 396.2 |
| B1m-a72baf1ebe0b | materialized_stream | 78.12 | 52.15 | 1.691 | 0 | 0.6546 | 0.1393 | 6.111e+05 | 44.3 | 6.347 | 225.5 | 583.6 |
| B1m-a977b655e40b | materialized_stream | 78.12 | 52.15 | 3.926 | 0 | 0.9373 | 0.157 | 4.267e+05 | 44.3 | 9.772 | 225.4 | 758.7 |
| B1m-acda9896fa7f | materialized_stream | 135 | 74.75 | 1.87 | 0 | 2.269 | 0.2033 | 1.763e+05 | 54.89 | 13 | 299 | 704.1 |
| B1m-aeb5df42ad1e | materialized_stream | 135 | 74.75 | 1.735 | 0 | 2.28 | 0.08397 | 1.754e+05 | 54.89 | 28.83 | 299 | 575.1 |
| B1m-b83cacce7eb1 | materialized_stream | 135 | 74.75 | 2.444 | 0 | 3.127 | 0.1374 | 1.279e+05 | 54.89 | 25.13 | 300.8 | 904.4 |
| B1m-c2bf9c8045d7 | materialized_stream | 78.12 | 52.15 | 3.326 | 0 | 0.7793 | 0.1207 | 5.133e+05 | 44.3 | 9.599 | 225.2 | 618 |
| B1m-c5301fa50906 | materialized_stream | 78.12 | 52.15 | 0.1477 | 0 | 0.6302 | 0.1021 | 6.347e+05 | 44.3 | 6.258 | 248.9 | 396.2 |
| B1m-c97b7524cef7 | materialized_stream | 78.12 | 52.15 | 2.796 | 0 | 0.7466 | 0.1505 | 5.358e+05 | 44.3 | 7.625 | 225.3 | 758 |
| B1m-ca68c2289da9 | materialized_stream | 135 | 74.75 | 2.806 | 0 | 3.012 | 0.1466 | 1.328e+05 | 54.89 | 23.28 | 298.7 | 837.1 |
| B1m-cb0a2863ca4c | materialized_stream | 135 | 74.75 | 2.001 | 0 | 2.274 | 0.123 | 1.759e+05 | 54.89 | 20.44 | 299 | 662.5 |
| B1m-cb7869a9fd8a | materialized_stream | 78.12 | 52.15 | 2.125 | 0 | 0.661 | 0.1889 | 6.051e+05 | 44.3 | 5.6 | 225.5 | 622.1 |
| B1m-cf07d1d390ed | materialized_stream | 78.12 | 52.15 | 2.814 | 0 | 0.8391 | 0.1519 | 4.767e+05 | 44.3 | 8.193 | 225.6 | 829.6 |
| B1m-d56442ced9d2 | materialized_stream | 78.12 | 52.15 | 1.782 | 0 | 0.65 | 0.134 | 6.153e+05 | 44.3 | 6.585 | 225.4 | 583.4 |
| B1m-d64b65b93482 | materialized_stream | 135 | 74.75 | 1.81 | 0 | 2.305 | 0.2056 | 1.735e+05 | 54.89 | 13.01 | 298.9 | 703.7 |
| B1m-e16dd3bef5e4 | materialized_stream | 135 | 74.75 | 3.322 | 0 | 2.829 | 0.1446 | 1.414e+05 | 54.89 | 22.77 | 299 | 837 |
| B1m-e1b1be652bca | materialized_stream | 135 | 74.75 | 1.97 | 0 | 2.289 | 0.1723 | 1.748e+05 | 54.89 | 15.2 | 298.9 | 617 |
| B1m-e292019a1b0f | materialized_stream | 78.12 | 52.15 | 1.708 | 0 | 0.6515 | 0.08791 | 6.139e+05 | 44.3 | 9.025 | 225.4 | 514.3 |
| B1m-e2c18f759fe1 | materialized_stream | 78.12 | 52.15 | 1.775 | 0 | 0.6718 | 0.1238 | 5.954e+05 | 44.3 | 7.069 | 225.6 | 617.4 |
| B1m-e462e5e35fd4 | materialized_stream | 78.12 | 52.15 | 0.15 | 0 | 0.6471 | 0.1021 | 6.182e+05 | 44.3 | 6.44 | 248.9 | 396.3 |
| B1m-e4ac3eaf8b25 | materialized_stream | 135 | 74.75 | 1.94 | 0 | 2.77 | 0.2018 | 1.444e+05 | 54.89 | 15.64 | 298.8 | 703.7 |
| B1m-e501f8b8cee9 | materialized_stream | 78.12 | 52.15 | 1.699 | 0 | 0.6119 | 0.09514 | 6.537e+05 | 44.3 | 8.049 | 225.5 | 495.7 |
| B1m-e65374380146 | materialized_stream | 135 | 74.75 | 0.2559 | 0 | 2.313 | 0.08642 | 1.729e+05 | 54.89 | 26.98 | 307 | 477.5 |
| B1m-ec8fb89bce98 | materialized_stream | 78.12 | 52.15 | 0.1433 | 0 | 0.5912 | 0.1619 | 6.766e+05 | 44.3 | 3.777 | 291.9 | 437.8 |
| B1m-eccf58703bca | materialized_stream | 78.12 | 52.15 | 2.202 | 0 | 0.6204 | 0.1998 | 6.448e+05 | 44.3 | 5.255 | 225.6 | 797 |
| B1m-f508f622ec06 | materialized_stream | 78.12 | 52.15 | 1.696 | 0 | 0.6254 | 0.1225 | 6.396e+05 | 44.3 | 6.723 | 225.7 | 618.3 |
| B1m-f65c7f2f35ba | materialized_stream | 78.12 | 52.15 | 1.696 | 0 | 0.6395 | 0.09737 | 6.255e+05 | 44.3 | 8.18 | 225.5 | 495.7 |
| B1m-f8e0a06ed457 | materialized_stream | 135 | 74.75 | 1.729 | 0 | 2.211 | 0.08221 | 1.809e+05 | 54.89 | 28.55 | 298.8 | 575.4 |
| B1m-ffa03c413929 | materialized_stream | 78.12 | 52.15 | 1.876 | 0 | 0.6396 | 0.1876 | 6.254e+05 | 44.3 | 5.215 | 225.6 | 621.4 |
| B0-865a24bff172 | materialized_stream | 61.13 | 11.61 | 0.1597 | 0 | 0.4147 | 0.4424 | 9.647e+04 | 5.528 | 1.107 | 228.4 | 334.1 |
| B0-e17b7a920b7a | materialized_stream | 61.13 | 11.61 | 0.1708 | 0 | 0.3438 | 0.4369 | 1.164e+05 | 5.528 | 0.9447 | 228.4 | 334.4 |
| B0-e44b8003e198 | materialized_stream | 61.13 | 11.61 | 0.1136 | 0 | 0.3087 | 0.4386 | 1.296e+05 | 5.528 | 0.8155 | 228.4 | 334.2 |
| B1-4d519f5cd634 | materialized_stream | 61.13 | 11.61 | 0.08404 | 0 | 0.2515 | 0.1951 | 1.59e+05 | 5.528 | 1.362 | 229 | 334.8 |
| B1-75460e1725af | materialized_stream | 61.13 | 11.61 | 0.08322 | 0 | 0.2231 | 0.1933 | 1.793e+05 | 5.528 | 1.227 | 229 | 335.4 |
| B1-ba879a0b00d3 | materialized_stream | 61.13 | 11.61 | 0.08875 | 0 | 0.4847 | 0.1802 | 8.253e+04 | 5.528 | 2.764 | 229 | 335 |
| B2-1798d179e18e | materialized_stream | 61.13 | 11.61 | 0.1761 | 0 | 0.2668 | 0.009523 | 1.499e+05 | 5.528 | 26.32 | 382.2 | 599 |
| B2-19ba9e8c52fc | materialized_stream | 61.13 | 11.61 | 0.1378 | 0 | 0.2367 | 0.01091 | 1.69e+05 | 5.528 | 20.6 | 382.4 | 598.9 |
| B2-e04937af9196 | materialized_stream | 61.13 | 11.61 | 0.1317 | 0 | 0.278 | 0.01251 | 1.439e+05 | 5.528 | 21.31 | 380 | 587.8 |
| B2r-26bc3f67b607 | materialized_stream | 61.13 | 11.61 | 0.1283 | 0 | 0.2269 | 0.01538 | 1.763e+05 | 5.528 | 14.07 | 381.9 | 562.2 |
| B2r-457e6e959098 | materialized_stream | 61.13 | 11.61 | 0.154 | 0 | 0.2463 | 0.01558 | 1.624e+05 | 5.528 | 15 | 381.9 | 562.3 |
| B2r-fae81166ef4f | materialized_stream | 61.13 | 11.61 | 0.1287 | 0 | 0.2401 | 0.01653 | 1.666e+05 | 5.528 | 13.87 | 382 | 562.3 |
| B3-a82fa96b4234 | materialized_stream | 61.13 | 11.61 | 0.1493 | 0 | 0.449 | 0.01897 | 8.908e+04 | 5.528 | 23.06 | 380.8 | 543.4 |
| B3-aa0a2ef81f48 | materialized_stream | 61.13 | 11.61 | 0.2626 | 0 | 0.3426 | 0.01885 | 1.168e+05 | 5.528 | 17.47 | 376.6 | 548.4 |
| B3-fb5beb8ef8b0 | materialized_stream | 61.13 | 11.61 | 0.1386 | 0 | 0.2371 | 0.01605 | 1.687e+05 | 5.528 | 14.07 | 380.6 | 543.3 |
| B3-789d030de581 | materialized_stream | 61.13 | 11.61 | 0.1312 | 0 | 0.3055 | 0.01801 | 1.309e+05 | 5.528 | 16.39 | 380.7 | 544.5 |
| B4-1c8397834c52 | materialized_stream | 61.13 | 11.61 | 0.1154 | 0 | 0.262 | 0.004765 | 1.527e+05 | 5.528 | 52.39 | 364.1 | 490.4 |
| B4u-425227ce15b5 | materialized_stream | 61.13 | 11.61 | 0.1312 | 0 | 0.2304 | 0.01552 | 1.736e+05 | 5.528 | 14.18 | 381.6 | 561.9 |
| B3-5138e8ce5341 | materialized_stream | 61.13 | 11.61 | 0.1907 | 0 | 0.2345 | 0.01955 | 1.706e+05 | 5.528 | 11.18 | 371.8 | 531.6 |
| B3-9522d5f34e23 | materialized_stream | 60.52 | 21 | 0.134 | 0 | 0.2374 | 0.007124 | 1.685e+05 | 5.528 | 31.44 | 617.9 | 769.4 |
| B3-bff786fcbcfc | materialized_stream | 70.76 | 39.93 | 0.1322 | 0 | 0.2353 | 0.0009241 | 1.7e+05 | 5.528 | 240 | 1069 | 1336 |
| B4-03226e0c445f | materialized_stream | 60.52 | 21 | 0.133 | 0 | 0.2405 | 0.002685 | 1.663e+05 | 5.528 | 84.18 | 632.8 | 787.4 |
| B4-495500e07423 | materialized_stream | 70.76 | 39.93 | 0.1311 | 0 | 0.2442 | 0.001119 | 1.638e+05 | 5.528 | 206.3 | 1078 | 1216 |
| B4-cb66a90a7e45 | materialized_stream | 61.13 | 11.61 | 0.1302 | 0 | 0.2486 | 0.009494 | 1.609e+05 | 5.528 | 24.87 | 374.4 | 500.5 |

## Correctness: prediction traces by workload, model and adaptation

Runs sharing a workload, a model and an adaptation identity (frozen for B0 / B0L / B1) must produce one trace digest, whatever the repeat, ingestion strategy, memory cap or executor (more than one digest is a correctness failure).

| workload | model | adaptation | distinct digests | digests |
|---|---|---|---|---|
| 023aa7152a66 | 06b570ba5fcd | frozen | 1 | 4dec841d9a46: 39 runs |
| 165ae9a97eba | 1573ab4d4ef4 | 43009bfb586a | 1 | e6d8c0825bd4: 1 runs |
| 165ae9a97eba | 1573ab4d4ef4 | 61ff7c746325 | 1 | 49e95a117d93: 1 runs |
| 165ae9a97eba | 1573ab4d4ef4 | d941cfb44066 | 1 | 27a1414eb993: 4 runs |
| 165ae9a97eba | 1573ab4d4ef4 | e8cf09633389 | 1 | 3e0118490be8: 3 runs |
| 165ae9a97eba | 1573ab4d4ef4 | f437089ee981 | 1 | aa7e32fad6ee: 3 runs |
| 165ae9a97eba | 1573ab4d4ef4 | frozen | 1 | 71221415125e: 6 runs |
| 165ae9a97eba | 6295cc281dd1 | 74bfdae50f15 | 1 | 04fb156ba43a: 1 runs |
| 165ae9a97eba | 6295cc281dd1 | e0d1e29eb58c | 1 | 9502ea1d13b1: 1 runs |
| 5fefe5a71600 | 314094971d00 | frozen | 1 | f7245884e114: 39 runs |
| 8b070f1e84c9 | 083bff8d0268 | 74bfdae50f15 | 1 | 9b8a6754c757: 1 runs |
| 8b070f1e84c9 | 083bff8d0268 | e0d1e29eb58c | 1 | 00d00e37174a: 1 runs |
| a9959484e77e | e3407b27d3ce | 74bfdae50f15 | 1 | 13a52634df9f: 1 runs |
| a9959484e77e | e3407b27d3ce | e0d1e29eb58c | 1 | dcb00411b618: 1 runs |
