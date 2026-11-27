## Rust retrieval on AWS: spark_spark-1127-1644_20261127_164732

Instance m7i-flex.large, ami-09cdee81def788c75, us-east-2c; CPU Intel(R) Xeon(R) Platinum 8488C.

Toolchain: rustc 1.100.0 (0ef1bc386 2026-11-09).

**Correctness:** 0 distributed-harness trials (direct and TCP) each matched the multiplicity-aware oracle on every vote cell; failed epochs: 0.

Rust columns below come from s3://cse542-g15/results/rust_aws/rust_spark-1127-0250_20261127_025258/.

### Spark baseline (same layouts, queries and grid; map = NumPy histogram per shard, reduce = sum)

42 Spark runs, every vote cell equal to the oracle. One executor core per worker host, one partition per shard (cached RDD), one Spark job per batch of 200 queries; the six-configuration grid (the histogram answers every configuration at once). Rust columns: the same grid over TCP.

| Positions | W | Spark q/s | Speedup vs W=1 | Efficiency | Rust B q/s | Rust C q/s | Rust B / Spark | App start ms | Load + cache ms | Batch p50 / p95 ms | Collected bytes | Executor JVM peak MiB | Python worker peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 (real) | 1 | 330.7 | 1.00 | 100% | 7,206 | 4,379 | 22× | 6,046 | 2,060 | 585.5 / 845.9 | 1,857,390 | 268 | 220 |
| 30,000 (real) | 2 | 493.0 | 1.49 | 75% | 13,895 | 8,476 | 28× | 6,232 | 2,039 | 373.6 / 666.9 | 3,714,780 | 282 | 221 |
| 30,000 (real) | 4 | 668.9 | 2.02 | 51% | 25,581 | 16,094 | 38× | 6,118 | 2,018 | 262.4 / 549.7 | 7,429,560 | 262 | 223 |
| 60,000 (synthetic, 2× copies) | 1 | 182.3 | 1.00 | 100% | 3,681 | 2,197 | 20× | 6,284 | 2,002 | 1,076.1 / 1,355.6 | 1,857,390 | 297 | 227 |
| 120,000 (synthetic, 4× copies) | 2 | 180.2 | – | –% | 3,672 | 2,204 | 20× | 6,215 | 2,146 | 1,107.2 / 1,348.3 | 3,714,780 | 297 | 227 |
| 240,000 (synthetic, 8× copies) | 1 | 48.3 | 1.00 | 100% | 921 | 539 | 19× | 5,817 | 2,289 | 4,110.5 / 4,353.2 | 1,857,390 | 350 | 223 |
| 240,000 (synthetic, 8× copies) | 2 | 95.4 | 1.97 | 99% | 1,841 | 1,095 | 19× | 6,125 | 2,168 | 2,068.7 / 2,310.6 | 3,714,780 | 306 | 223 |
| 240,000 (synthetic, 8× copies) | 4 | 173.3 | 3.59 | 90% | 3,653 | 2,197 | 21× | 6,205 | 2,145 | 1,125.3 / 1,406.9 | 7,429,560 | 311 | 223 |
| 480,000 (synthetic, 16× copies) | 2 | 48.6 | – | –% | 928 | 540 | 19× | 5,988 | 2,265 | 4,131.8 / 4,344.8 | 3,714,780 | 406 | 227 |
| 960,000 (synthetic, 32× copies) | 1 | 11.0 | 1.00 | 100% | 233 | 131 | 21× | 6,071 | 2,915 | 18,266.5 / 19,253.3 | 1,857,390 | 705 | 344 |
| 960,000 (synthetic, 32× copies) | 2 | 22.6 | 2.06 | 103% | 465 | 267 | 21× | 5,953 | 2,514 | 8,863.4 / 9,220.1 | 3,714,780 | 733 | 232 |
| 960,000 (synthetic, 32× copies) | 4 | 46.9 | 4.28 | 107% | 923 | 536 | 20× | 6,186 | 2,302 | 4,233.3 / 4,498.8 | 7,429,560 | 410 | 227 |

Spark weak scaling (positions per worker fixed):

| Positions per worker | W=1 | W=2 | W=4 | Efficiency W=2 | Efficiency W=4 |
|---|---:|---:|---:|---:|---:|
| 60,000 | 182.3 | 180.2 | 173.3 | 99% | 95% |
| 240,000 | 48.3 | 48.6 | 46.9 | 101% | 97% |

Spark single-query latency (batch 1, first 200 queries), p50 / p95 ms (Rust B grid p50 over TCP):

| Positions | W=1 | W=2 | W=4 |
|---|---:|---:|---:|
| 30,000 (real) | 117.1 / 191.3 (0.39) | 118.2 / 195.2 (0.33) | 124.4 / 194.0 (0.30) |
| 960,000 (synthetic, 32× copies) | 477.1 / 555.8 (5.84) | 281.4 / 379.8 (2.57) | 197.6 / 285.2 (1.39) |

**Cost (estimate):** 5 × instance for 0.62 h of script time at $0.0958/h = $0.30 EC2 + $0.01 EBS; script wall time only; add setup (~10 min per node) for the bill.
