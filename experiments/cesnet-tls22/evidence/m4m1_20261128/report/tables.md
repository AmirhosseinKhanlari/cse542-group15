# M4-M1 tables

## Index sizes (1M rows)

| FS | Arm | Groups | Payload bytes | Plain payload bytes | Compression ratio | Saving | File bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | mantis | 100 | 7,272,792 | 13,289,472 | 1.83 | 45.3% | 7,402,616 |
| A | plain_classes | 100 | 12,902,400 | 13,289,472 | 1.03 | 2.9% | 13,032,208 |
| A | plain_tokens | 103 | 13,289,472 | 13,289,472 | 1.00 | 0.0% | 13,419,280 |
| A | rrr_classes | 100 | 7,272,792 | 13,289,472 | 1.83 | 45.3% | 7,402,616 |
| A | rrr_tokens | 103 | 7,321,952 | 13,289,472 | 1.82 | 44.9% | 7,451,776 |
| B | mantis | 459 | 34,274,408 | 62,834,688 | 1.83 | 45.5% | 34,406,552 |
| B | plain_classes | 459 | 59,222,016 | 62,834,688 | 1.06 | 5.7% | 59,354,144 |
| B | plain_tokens | 487 | 62,834,688 | 62,834,688 | 1.00 | 0.0% | 62,966,816 |
| B | rrr_classes | 459 | 34,274,408 | 62,834,688 | 1.83 | 45.5% | 34,406,552 |
| B | rrr_tokens | 487 | 36,964,096 | 62,834,688 | 1.70 | 41.2% | 37,096,240 |

## Construction (uncapped, median of reps)

| FS/arm | Build ms | Build VmHWM MiB | Heap peak MiB | Reps |
| --- | ---: | ---: | ---: | ---: |
| A/mantis | 173 | 5.4 | 4.1 | 3 |
| A/plain_classes | 157 | 4.2 | 3.1 | 3 |
| A/plain_tokens | 114 | 4.4 | 3.1 | 3 |
| A/rrr_classes | 173 | 5.6 | 4.1 | 3 |
| A/rrr_tokens | 131 | 5.5 | 4.1 | 3 |
| B/mantis | 864 | 17.8 | 15.6 | 3 |
| B/plain_classes | 780 | 12.6 | 11.3 | 3 |
| B/plain_tokens | 693 | 12.8 | 11.5 | 3 |
| B/rrr_classes | 853 | 17.3 | 15.6 | 3 |
| B/rrr_tokens | 641 | 17.7 | 15.9 | 3 |

## Construction under caps

| FS/arm | Cap | Result | cgroup peak MiB | VmHWM MiB |
| --- | --- | --- | ---: | ---: |
| A/plain_tokens | 128m | ok | 38.8 | 5.5 |
| A/plain_classes | 128m | ok | 38.5 | 5.7 |
| A/rrr_tokens | 128m | ok | 36.4 | 9.2 |
| A/mantis | 128m | ok | 37.0 | 9.8 |
| B/plain_tokens | 128m | ok | 128.0 | 19.3 |
| B/plain_tokens | 64m | ok | 64.0 | 19.3 |
| B/plain_tokens | 32m | ok | 32.0 | 19.6 |
| B/plain_classes | 128m | ok | 128.0 | 19.2 |
| B/plain_classes | 64m | ok | 64.0 | 19.1 |
| B/plain_classes | 32m | ok | 32.0 | 19.0 |
| B/rrr_tokens | 128m | ok | 128.0 | 37.6 |
| B/rrr_tokens | 64m | ok | 64.0 | 37.4 |
| B/rrr_tokens | 32m | ok | 32.0 | 17.7 |
| B/mantis | 128m | ok | 128.0 | 35.6 |
| B/mantis | 64m | ok | 64.0 | 35.4 |
| B/mantis | 32m | ok | 32.0 | 17.8 |
| A/plain_tokens | 64m | ok | 37.6 | 4.4 |
| A/plain_tokens | 32m | ok | 32.0 | 4.4 |
| A/plain_classes | 64m | ok | 37.3 | 4.2 |
| A/plain_classes | 32m | ok | 32.0 | 4.3 |
| A/rrr_tokens | 64m | ok | 33.0 | 5.4 |
| A/rrr_tokens | 32m | ok | 32.0 | 5.5 |
| A/mantis | 64m | ok | 32.9 | 5.4 |
| A/mantis | 32m | ok | 32.0 | 5.4 |
| A/rrr_classes | 128m | ok | 33.3 | 5.6 |
| A/rrr_classes | 64m | ok | 33.1 | 5.6 |
| A/rrr_classes | 32m | ok | 32.0 | 5.6 |
| B/rrr_classes | 128m | ok | 128.0 | 17.8 |
| B/rrr_classes | 64m | ok | 64.0 | 17.8 |
| B/rrr_classes | 32m | ok | 32.0 | 17.3 |

## Decode

| FS/arm | Mode | Sequential MB/s | Random 64-bit ns | RssAnon MiB | RssFile MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| A/plain_tokens | heap | 39863.3 | 6.2 | 12.9 | 1.8 |
| A/plain_tokens | mmap | 2890.9 | 7.2 | 0.1 | 14.6 |
| A/plain_classes | heap | 31466.0 | 7.3 | 12.6 | 1.8 |
| A/plain_classes | mmap | 2492.5 | 6.9 | 0.1 | 14.2 |
| A/rrr_tokens | heap | 39.5 | 558.6 | 7.3 | 1.8 |
| A/rrr_tokens | mmap | 39.1 | 568.4 | 0.2 | 8.9 |
| A/mantis | heap | 38.1 | 552.7 | 7.2 | 1.8 |
| A/mantis | mmap | 38.1 | 551.2 | 0.2 | 8.8 |
| B/plain_tokens | heap | 37928.7 | 9.5 | 60.2 | 1.8 |
| B/plain_tokens | mmap | 2976.2 | 10.2 | 0.1 | 61.8 |
| B/plain_classes | heap | 36046.2 | 9.4 | 56.7 | 1.8 |
| B/plain_classes | mmap | 2983.4 | 10.2 | 0.1 | 58.3 |
| B/rrr_tokens | heap | 36.4 | 905.4 | 35.6 | 1.7 |
| B/rrr_tokens | mmap | 36.1 | 854.4 | 0.2 | 37.1 |
| B/mantis | heap | 33.7 | 771.9 | 33.0 | 1.8 |
| B/mantis | mmap | 35.7 | 781.7 | 0.2 | 34.5 |
| A/rrr_classes | heap | 65.9 | 301.5 | 7.2 | 1.7 |
| A/rrr_classes | mmap | 65.4 | 300.1 | 0.2 | 8.8 |
| B/rrr_classes | heap | 64.6 | 409.0 | 33.0 | 1.7 |
| B/rrr_classes | mmap | 64.0 | 409.6 | 0.2 | 34.5 |

## Queries, uncapped (median of reps)

| FS/arm/mode/batch/config | q/s | p50 ms | p95 ms | Load ms | Load anon MiB | Load file MiB | Query VmHWM MiB | Query heap MiB | cgroup peak MiB | Reps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A/b/load/b1/broad | 367.5 | 2.74 | 2.91 | 31.0 | 21.2 | 1.8 | 39.4 | 0.09 | 64.4 | 2 |
| A/b/load/b1/tight | 455.4 | 2.29 | 2.33 | 28.6 | 21.2 | 1.8 | 39.4 | 0.08 | 64.3 | 2 |
| A/ck/load/b1/broad | 2,457.6 | 0.36 | 0.50 | 74.3 | 21.2 | 1.8 | 36.1 | 0.63 | 64.4 | 2 |
| A/ck/load/b1/tight | 2,845.0 | 0.36 | 0.37 | 44.9 | 21.2 | 1.8 | 36.1 | 0.60 | 64.4 | 2 |
| A/mantis/heap/b1/broad | 13.7 | 71.90 | 76.66 | 23.5 | 7.3 | 1.8 | 9.9 | 0.80 | 16.4 | 2 |
| A/mantis/heap/b1/tight | 13.6 | 74.36 | 96.32 | 45.1 | 7.3 | 1.8 | 9.9 | 0.77 | 16.5 | 2 |
| A/mantis/heap/b8/tight | 33.4 | 71.21 | 73.05 | 6.0 | 7.3 | 1.8 | 14.6 | 5.85 | 21.0 | 1 |
| A/mantis/mmap/b1/broad | 13.7 | 71.94 | 75.46 | 1.4 | 0.2 | 2.0 | 9.9 | 0.80 | 9.3 | 2 |
| A/mantis/mmap/b1/tight | 13.5 | 72.43 | 76.74 | 1.9 | 0.2 | 2.0 | 9.9 | 0.77 | 9.3 | 2 |
| A/plain_classes/heap/b1/broad | 1,660.9 | 0.56 | 0.70 | 14.6 | 12.7 | 1.8 | 15.1 | 0.65 | 27.0 | 2 |
| A/plain_classes/heap/b1/tight | 1,851.7 | 0.55 | 0.57 | 11.7 | 12.7 | 1.8 | 15.0 | 0.62 | 27.0 | 2 |
| A/plain_classes/mmap/b1/broad | 1,771.6 | 0.52 | 0.67 | 1.1 | 0.2 | 1.9 | 15.1 | 0.65 | 14.5 | 2 |
| A/plain_classes/mmap/b1/tight | 1,978.4 | 0.51 | 0.53 | 1.2 | 0.2 | 1.9 | 15.1 | 0.62 | 14.6 | 2 |
| A/plain_tokens/heap/b1/broad | 1,664.1 | 0.55 | 0.71 | 22.8 | 13.0 | 1.8 | 15.4 | 0.65 | 27.7 | 2 |
| A/plain_tokens/heap/b1/tight | 1,683.5 | 0.60 | 0.63 | 18.6 | 13.0 | 1.8 | 15.4 | 0.62 | 27.7 | 2 |
| A/plain_tokens/mmap/b1/broad | 1,693.2 | 0.55 | 0.70 | 2.0 | 0.2 | 1.9 | 15.4 | 0.65 | 14.9 | 2 |
| A/plain_tokens/mmap/b1/tight | 1,640.1 | 0.62 | 0.63 | 1.2 | 0.2 | 1.9 | 15.4 | 0.62 | 14.9 | 2 |
| A/rrr_classes/heap/b1/broad | 24.9 | 40.71 | 41.64 | 4.1 | 7.3 | 1.8 | 9.8 | 0.80 | 16.4 | 2 |
| A/rrr_classes/heap/b1/tight | 24.7 | 40.89 | 42.69 | 7.8 | 7.3 | 1.8 | 9.8 | 0.77 | 16.4 | 2 |
| A/rrr_classes/heap/b8/tight | 58.1 | 40.57 | 41.67 | 4.9 | 7.3 | 1.7 | 14.5 | 5.85 | 21.0 | 1 |
| A/rrr_classes/mmap/b1/broad | 24.7 | 40.64 | 41.50 | 1.0 | 0.2 | 2.0 | 9.8 | 0.80 | 9.4 | 2 |
| A/rrr_classes/mmap/b1/tight | 25.0 | 40.53 | 41.52 | 1.0 | 0.2 | 2.0 | 9.8 | 0.77 | 9.4 | 2 |
| A/rrr_tokens/heap/b1/broad | 13.8 | 72.07 | 73.75 | 8.6 | 7.3 | 1.8 | 9.9 | 0.82 | 16.6 | 2 |
| A/rrr_tokens/heap/b1/tight | 13.3 | 72.68 | 77.21 | 5.0 | 7.3 | 1.8 | 9.9 | 0.79 | 16.5 | 2 |
| A/rrr_tokens/heap/b8/tight | 33.7 | 71.96 | 73.25 | 17.9 | 7.3 | 1.8 | 14.6 | 5.90 | 21.3 | 1 |
| A/rrr_tokens/mmap/b1/broad | 13.9 | 73.32 | 87.04 | 1.2 | 0.2 | 2.0 | 9.9 | 0.82 | 9.5 | 2 |
| A/rrr_tokens/mmap/b1/tight | 13.7 | 72.42 | 73.86 | 1.6 | 0.2 | 2.0 | 9.9 | 0.79 | 9.4 | 2 |
| B/b/load/b1/broad | 283.1 | 3.67 | 4.05 | 118.0 | 106.0 | 1.8 | 162.4 | 0.11 | 319.5 | 2 |
| B/b/load/b1/tight | 171.2 | 5.91 | 6.05 | 157.5 | 106.0 | 1.8 | 162.4 | 0.09 | 319.4 | 2 |
| B/ck/load/b1/broad | 352.7 | 1.35 | 2.81 | 232.7 | 106.0 | 1.8 | 167.1 | 1.01 | 319.5 | 2 |
| B/ck/load/b1/tight | 613.3 | 1.65 | 1.74 | 392.2 | 106.0 | 1.8 | 167.0 | 0.84 | 317.8 | 2 |
| B/mantis/heap/b1/broad | 4.4 | 226.90 | 257.40 | 65.8 | 33.2 | 1.8 | 36.7 | 2.39 | 69.7 | 2 |
| B/mantis/heap/b1/tight | 3.4 | 318.07 | 385.73 | 63.3 | 33.2 | 1.8 | 37.3 | 2.23 | 69.9 | 2 |
| B/mantis/heap/b8/tight | 6.8 | 383.78 | 437.52 | 83.0 | 33.2 | 1.8 | 44.4 | 11.16 | 81.3 | 1 |
| B/mantis/mmap/b1/broad | 4.3 | 228.69 | 278.55 | 5.6 | 0.3 | 2.0 | 36.6 | 2.39 | 36.9 | 2 |
| B/mantis/mmap/b1/tight | 3.4 | 313.54 | 357.64 | 6.1 | 0.3 | 2.0 | 37.3 | 2.23 | 37.1 | 2 |
| B/plain_classes/heap/b1/broad | 489.1 | 1.85 | 3.43 | 51.6 | 57.0 | 1.8 | 59.7 | 1.04 | 116.1 | 2 |
| B/plain_classes/heap/b1/tight | 385.2 | 2.59 | 2.86 | 58.1 | 57.0 | 1.8 | 60.4 | 0.87 | 116.8 | 2 |
| B/plain_classes/mmap/b1/broad | 451.7 | 1.83 | 3.43 | 3.3 | 0.3 | 1.9 | 59.7 | 1.04 | 59.5 | 2 |
| B/plain_classes/mmap/b1/tight | 393.2 | 2.56 | 2.85 | 4.3 | 0.3 | 1.9 | 60.4 | 0.87 | 60.2 | 2 |
| B/plain_tokens/heap/b1/broad | 330.2 | 2.51 | 4.02 | 78.8 | 60.4 | 1.8 | 63.2 | 1.04 | 123.2 | 2 |
| B/plain_tokens/heap/b1/tight | 296.2 | 3.49 | 3.58 | 70.9 | 60.4 | 1.8 | 63.9 | 0.87 | 123.6 | 2 |
| B/plain_tokens/mmap/b1/broad | 436.1 | 2.13 | 3.58 | 3.2 | 0.3 | 1.9 | 63.2 | 1.04 | 63.0 | 2 |
| B/plain_tokens/mmap/b1/tight | 344.7 | 2.91 | 3.46 | 5.0 | 0.3 | 1.9 | 63.9 | 0.87 | 63.6 | 2 |
| B/rrr_classes/heap/b1/broad | 4.3 | 222.60 | 251.58 | 38.9 | 33.2 | 1.8 | 36.7 | 2.39 | 69.7 | 2 |
| B/rrr_classes/heap/b1/tight | 4.4 | 220.58 | 253.08 | 32.7 | 33.2 | 1.8 | 37.3 | 2.23 | 69.9 | 2 |
| B/rrr_classes/heap/b8/tight | 12.2 | 223.55 | 252.43 | 42.6 | 33.2 | 1.8 | 44.4 | 11.16 | 81.1 | 1 |
| B/rrr_classes/mmap/b1/broad | 4.4 | 223.49 | 251.76 | 4.6 | 0.3 | 2.0 | 36.7 | 2.39 | 37.0 | 2 |
| B/rrr_classes/mmap/b1/tight | 4.4 | 219.50 | 251.32 | 2.5 | 0.3 | 2.0 | 37.3 | 2.23 | 37.1 | 2 |
| B/rrr_tokens/heap/b1/broad | 3.5 | 284.31 | 313.55 | 32.8 | 35.7 | 1.8 | 39.3 | 1.89 | 74.6 | 2 |
| B/rrr_tokens/heap/b1/tight | 2.1 | 492.93 | 521.14 | 34.8 | 35.7 | 1.8 | 39.9 | 1.73 | 75.2 | 2 |
| B/rrr_tokens/heap/b8/tight | 5.8 | 500.22 | 520.40 | 96.7 | 35.7 | 1.8 | 49.5 | 11.59 | 86.4 | 1 |
| B/rrr_tokens/mmap/b1/broad | 3.6 | 281.92 | 299.03 | 4.4 | 0.3 | 2.0 | 39.2 | 1.89 | 39.1 | 2 |
| B/rrr_tokens/mmap/b1/tight | 2.8 | 386.30 | 411.22 | 5.6 | 0.3 | 2.0 | 40.0 | 1.73 | 39.8 | 2 |

## Queries under caps (tight configuration, 1 rep)

| FS/arm/mode/batch | Cap | Result | q/s | p50 ms | cgroup peak MiB | Query VmHWM MiB | RssAnon MiB | RssFile MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A/b/load/b1 | 128m | ok | 378.4 | 2.29 | 64.3 | 39.4 | 37.6 | 1.8 |
| A/b/load/b1 | 64m | ok | 437.3 | 2.33 | 64.0 | 39.4 | 37.6 | 1.8 |
| A/b/load/b1 | 32m | OOM-killed | — | — | — | — | — | — |
| A/ck/load/b1 | 128m | ok | 2,810.9 | 0.36 | 64.4 | 36.1 | 34.3 | 1.8 |
| A/ck/load/b1 | 64m | ok | 2,524.9 | 0.37 | 64.0 | 36.1 | 34.3 | 1.8 |
| A/ck/load/b1 | 32m | OOM-killed | — | — | — | — | — | — |
| A/mantis/heap/b1 | 128m | ok | 13.7 | 71.51 | 16.3 | 9.9 | 8.1 | 1.8 |
| A/mantis/heap/b1 | 64m | ok | 13.9 | 71.17 | 16.5 | 9.9 | 8.1 | 1.7 |
| A/mantis/heap/b1 | 32m | ok | 14.1 | 71.65 | 16.4 | 9.9 | 8.1 | 1.8 |
| A/mantis/heap/b8 | 128m | ok | 33.7 | 71.85 | 21.2 | 14.6 | 12.8 | 1.7 |
| A/mantis/heap/b8 | 64m | ok | 32.9 | 73.10 | 21.1 | 14.6 | 12.8 | 1.7 |
| A/mantis/heap/b8 | 32m | ok | 33.9 | 72.21 | 21.2 | 14.6 | 12.8 | 1.8 |
| A/mantis/mmap/b1 | 128m | ok | 13.9 | 71.73 | 9.4 | 9.8 | 1.0 | 8.8 |
| A/mantis/mmap/b1 | 64m | ok | 14.1 | 71.94 | 9.4 | 9.9 | 1.0 | 8.8 |
| A/mantis/mmap/b1 | 32m | ok | 13.8 | 71.98 | 9.4 | 9.9 | 1.0 | 8.8 |
| A/plain_classes/heap/b1 | 128m | ok | 1,243.0 | 0.65 | 26.9 | 15.1 | 13.3 | 1.8 |
| A/plain_classes/heap/b1 | 64m | ok | 1,067.6 | 0.87 | 27.0 | 15.1 | 13.3 | 1.8 |
| A/plain_classes/heap/b1 | 32m | ok | 1,964.3 | 0.52 | 27.0 | 15.1 | 13.3 | 1.8 |
| A/plain_classes/mmap/b1 | 128m | ok | 1,964.6 | 0.52 | 14.6 | 15.1 | 0.8 | 14.2 |
| A/plain_classes/mmap/b1 | 64m | ok | 1,829.3 | 0.52 | 14.5 | 15.1 | 0.8 | 14.2 |
| A/plain_classes/mmap/b1 | 32m | ok | 1,972.8 | 0.51 | 14.5 | 15.1 | 0.8 | 14.2 |
| A/plain_tokens/heap/b1 | 128m | ok | 1,727.4 | 0.55 | 27.7 | 15.4 | 13.6 | 1.8 |
| A/plain_tokens/heap/b1 | 64m | ok | 1,727.3 | 0.56 | 28.0 | 15.4 | 13.6 | 1.8 |
| A/plain_tokens/heap/b1 | 32m | ok | 1,785.8 | 0.54 | 27.7 | 15.4 | 13.6 | 1.8 |
| A/plain_tokens/mmap/b1 | 128m | ok | 1,857.0 | 0.54 | 15.0 | 15.4 | 0.8 | 14.6 |
| A/plain_tokens/mmap/b1 | 64m | ok | 1,743.9 | 0.55 | 14.9 | 15.4 | 0.8 | 14.6 |
| A/plain_tokens/mmap/b1 | 32m | ok | 1,503.0 | 0.67 | 15.0 | 15.4 | 0.8 | 14.6 |
| A/rrr_classes/heap/b1 | 128m | ok | 25.2 | 40.52 | 16.4 | 9.8 | 8.1 | 1.8 |
| A/rrr_classes/heap/b1 | 64m | ok | 25.2 | 40.58 | 16.4 | 9.8 | 8.1 | 1.7 |
| A/rrr_classes/heap/b1 | 32m | ok | 24.4 | 40.56 | 16.4 | 9.8 | 8.1 | 1.8 |
| A/rrr_classes/heap/b8 | 128m | ok | 60.0 | 40.56 | 21.1 | 14.5 | 12.8 | 1.8 |
| A/rrr_classes/heap/b8 | 64m | ok | 59.9 | 40.72 | 21.0 | 14.5 | 12.8 | 1.8 |
| A/rrr_classes/heap/b8 | 32m | ok | 59.5 | 40.80 | 21.1 | 14.5 | 12.8 | 1.8 |
| A/rrr_classes/mmap/b1 | 128m | ok | 25.0 | 40.57 | 9.4 | 9.8 | 1.0 | 8.8 |
| A/rrr_classes/mmap/b1 | 64m | ok | 24.6 | 40.67 | 9.4 | 9.8 | 1.0 | 8.8 |
| A/rrr_classes/mmap/b1 | 32m | ok | 23.2 | 41.26 | 9.2 | 9.8 | 1.0 | 8.8 |
| A/rrr_tokens/heap/b1 | 128m | ok | 13.5 | 73.38 | 16.6 | 9.9 | 8.2 | 1.8 |
| A/rrr_tokens/heap/b1 | 64m | ok | 13.8 | 73.31 | 16.5 | 9.9 | 8.2 | 1.8 |
| A/rrr_tokens/heap/b1 | 32m | ok | 13.8 | 72.16 | 16.6 | 9.9 | 8.2 | 1.8 |
| A/rrr_tokens/heap/b8 | 128m | ok | 33.5 | 72.64 | 21.3 | 14.6 | 12.9 | 1.8 |
| A/rrr_tokens/heap/b8 | 64m | ok | 33.6 | 72.59 | 21.3 | 14.6 | 12.9 | 1.8 |
| A/rrr_tokens/heap/b8 | 32m | ok | 33.8 | 72.38 | 21.3 | 14.6 | 12.9 | 1.8 |
| A/rrr_tokens/mmap/b1 | 128m | ok | 13.2 | 72.19 | 9.6 | 9.9 | 1.1 | 8.9 |
| A/rrr_tokens/mmap/b1 | 64m | ok | 13.9 | 71.91 | 9.5 | 9.9 | 1.1 | 8.9 |
| A/rrr_tokens/mmap/b1 | 32m | ok | 12.2 | 72.39 | 9.5 | 9.9 | 1.1 | 8.9 |
| B/b/load/b1 | 128m | OOM-killed | — | — | — | — | — | — |
| B/b/load/b1 | 64m | OOM-killed | — | — | — | — | — | — |
| B/b/load/b1 | 32m | OOM-killed | — | — | — | — | — | — |
| B/ck/load/b1 | 128m | OOM-killed | — | — | — | — | — | — |
| B/ck/load/b1 | 64m | OOM-killed | — | — | — | — | — | — |
| B/ck/load/b1 | 32m | OOM-killed | — | — | — | — | — | — |
| B/mantis/heap/b1 | 128m | ok | 4.4 | 224.16 | 69.8 | 37.3 | 35.6 | 1.8 |
| B/mantis/heap/b1 | 64m | ok | 4.4 | 227.58 | 64.0 | 37.3 | 35.6 | 1.8 |
| B/mantis/heap/b1 | 32m | OOM-killed | — | — | — | — | — | — |
| B/mantis/heap/b8 | 128m | ok | 11.4 | 224.99 | 76.9 | 44.4 | 42.6 | 1.8 |
| B/mantis/heap/b8 | 64m | ok | 11.9 | 224.84 | 64.0 | 44.4 | 42.6 | 1.7 |
| B/mantis/heap/b8 | 32m | OOM-killed | — | — | — | — | — | — |
| B/mantis/mmap/b1 | 128m | ok | 4.3 | 221.17 | 36.9 | 37.3 | 2.7 | 34.6 |
| B/mantis/mmap/b1 | 64m | ok | 4.3 | 221.57 | 37.1 | 37.3 | 2.7 | 34.6 |
| B/mantis/mmap/b1 | 32m | ok | 4.1 | 242.69 | 32.0 | 32.3 | 2.7 | 28.2 |
| B/plain_classes/heap/b1 | 128m | ok | 647.3 | 1.52 | 116.7 | 60.4 | 58.6 | 1.8 |
| B/plain_classes/heap/b1 | 64m | ok | 660.5 | 1.67 | 64.0 | 60.4 | 58.6 | 1.8 |
| B/plain_classes/heap/b1 | 32m | OOM-killed | — | — | — | — | — | — |
| B/plain_classes/mmap/b1 | 128m | ok | 690.0 | 1.43 | 60.3 | 60.4 | 2.0 | 58.4 |
| B/plain_classes/mmap/b1 | 64m | ok | 518.2 | 1.58 | 60.2 | 60.4 | 2.0 | 58.4 |
| B/plain_classes/mmap/b1 | 32m | ok | 22.3 | 43.79 | 32.0 | 31.6 | 2.0 | 27.4 |
| B/plain_tokens/heap/b1 | 128m | ok | 562.9 | 1.74 | 123.6 | 63.9 | 62.1 | 1.8 |
| B/plain_tokens/heap/b1 | 64m | ok | 604.2 | 1.65 | 64.0 | 63.9 | 62.1 | 1.8 |
| B/plain_tokens/heap/b1 | 32m | OOM-killed | — | — | — | — | — | — |
| B/plain_tokens/mmap/b1 | 128m | ok | 587.9 | 1.95 | 63.6 | 63.8 | 2.0 | 61.8 |
| B/plain_tokens/mmap/b1 | 64m | ok | 613.1 | 1.63 | 63.6 | 63.9 | 2.0 | 61.8 |
| B/plain_tokens/mmap/b1 | 32m | ok | 18.4 | 53.72 | 32.0 | 32.1 | 2.0 | 29.2 |
| B/rrr_classes/heap/b1 | 128m | ok | 4.5 | 219.51 | 69.8 | 37.3 | 35.6 | 1.8 |
| B/rrr_classes/heap/b1 | 64m | ok | 4.4 | 224.15 | 64.0 | 37.3 | 35.6 | 1.8 |
| B/rrr_classes/heap/b1 | 32m | OOM-killed | — | — | — | — | — | — |
| B/rrr_classes/heap/b8 | 128m | ok | 12.3 | 219.99 | 76.9 | 44.4 | 42.6 | 1.8 |
| B/rrr_classes/heap/b8 | 64m | ok | 12.1 | 223.43 | 64.0 | 44.4 | 42.6 | 1.7 |
| B/rrr_classes/heap/b8 | 32m | OOM-killed | — | — | — | — | — | — |
| B/rrr_classes/mmap/b1 | 128m | ok | 4.5 | 218.26 | 37.0 | 37.3 | 2.7 | 34.6 |
| B/rrr_classes/mmap/b1 | 64m | ok | 4.3 | 224.37 | 37.1 | 37.3 | 2.7 | 34.6 |
| B/rrr_classes/mmap/b1 | 32m | ok | 4.0 | 240.95 | 32.0 | 32.2 | 2.7 | 28.2 |
| B/rrr_tokens/heap/b1 | 128m | ok | 3.6 | 280.44 | 75.2 | 40.0 | 36.7 | 1.8 |
| B/rrr_tokens/heap/b1 | 64m | ok | 3.5 | 280.90 | 64.0 | 40.0 | 36.7 | 1.8 |
| B/rrr_tokens/heap/b1 | 32m | OOM-killed | — | — | — | — | — | — |
| B/rrr_tokens/heap/b8 | 128m | ok | 10.9 | 279.12 | 84.5 | 49.5 | 47.7 | 1.8 |
| B/rrr_tokens/heap/b8 | 64m | ok | 10.6 | 286.10 | 64.0 | 49.5 | 47.7 | 1.8 |
| B/rrr_tokens/heap/b8 | 32m | OOM-killed | — | — | — | — | — | — |
| B/rrr_tokens/mmap/b1 | 128m | ok | 3.7 | 286.61 | 39.8 | 39.7 | 1.4 | 37.1 |
| B/rrr_tokens/mmap/b1 | 64m | ok | 3.6 | 287.23 | 39.9 | 40.0 | 1.4 | 37.1 |
| B/rrr_tokens/mmap/b1 | 32m | ok | 3.3 | 308.00 | 32.0 | 32.6 | 1.4 | 29.2 |

## Fair constrained-memory comparison (one shared budget per feature set, tight configuration)

| FS/arm/mode | Budget | Rep | Result | q/s | p50 ms | VmHWM MiB | RssAnon MiB | RssFile MiB | cgroup peak MiB | cgroup anon MiB | cgroup file MiB | Major faults | File refaults | memory.events |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A/mantis/heap | 12m | 0 | ok | 23.8 | 41.46 | 9.8 | 8.1 | 1.8 | 12.0 | 1.0 | 3.6 | 4 | 0 | low 0;high 0;max 17;oom 0;oom_kill 0;oom_group_kill 0 |
| A/mantis/heap | 12m | 1 | ok | 23.4 | 40.97 | 9.8 | 8.1 | 1.8 | 12.0 | 1.0 | 3.6 | 4 | 0 | low 0;high 0;max 17;oom 0;oom_kill 0;oom_group_kill 0 |
| A/mantis/mmap | 12m | 0 | ok | 23.6 | 40.89 | 9.8 | 1.0 | 8.8 | 9.4 | 1.0 | 7.8 | 54 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| A/mantis/mmap | 12m | 1 | ok | 24.3 | 40.78 | 9.8 | 1.0 | 8.8 | 9.4 | 1.0 | 7.8 | 54 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| A/plain_classes/heap | 12m | 0 | OOM-killed | — | — | — | — | — | — | — | — | None | None | None |
| A/plain_classes/heap | 12m | 1 | OOM-killed | — | — | — | — | — | — | — | — | None | None | None |
| A/plain_classes/mmap | 12m | 0 | ok | 284.6 | 3.21 | 12.5 | 0.8 | 10.4 | 12.0 | 0.8 | 10.7 | 12934 | 123756 | low 0;high 0;max 2355;oom 0;oom_kill 0;oom_group_kill 0 |
| A/plain_classes/mmap | 12m | 1 | ok | 236.4 | 3.58 | 12.5 | 0.8 | 10.9 | 12.0 | 0.8 | 10.8 | 12948 | 128553 | low 0;high 0;max 2491;oom 0;oom_kill 0;oom_group_kill 0 |
| A/plain_tokens/heap | 12m | 0 | OOM-killed | — | — | — | — | — | — | — | — | None | None | None |
| A/plain_tokens/heap | 12m | 1 | OOM-killed | — | — | — | — | — | — | — | — | None | None | None |
| A/plain_tokens/mmap | 12m | 0 | ok | 226.2 | 5.37 | 12.5 | 0.8 | 11.0 | 12.0 | 0.8 | 10.8 | 15621 | 182809 | low 0;high 0;max 3513;oom 0;oom_kill 0;oom_group_kill 0 |
| A/plain_tokens/mmap | 12m | 1 | ok | 206.0 | 4.87 | 12.5 | 0.8 | 10.8 | 12.0 | 0.8 | 10.7 | 15360 | 177912 | low 0;high 0;max 3405;oom 0;oom_kill 0;oom_group_kill 0 |
| A/rrr_classes/heap | 12m | 0 | ok | 24.2 | 40.99 | 9.8 | 8.1 | 1.8 | 12.0 | 1.0 | 3.6 | 4 | 0 | low 0;high 0;max 17;oom 0;oom_kill 0;oom_group_kill 0 |
| A/rrr_classes/heap | 12m | 1 | ok | 24.8 | 41.08 | 9.8 | 8.1 | 1.8 | 12.0 | 1.0 | 3.6 | 4 | 0 | low 0;high 0;max 17;oom 0;oom_kill 0;oom_group_kill 0 |
| A/rrr_classes/mmap | 12m | 0 | ok | 23.7 | 40.65 | 9.8 | 1.0 | 8.8 | 9.4 | 1.0 | 7.8 | 57 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| A/rrr_classes/mmap | 12m | 1 | ok | 21.9 | 41.46 | 9.8 | 1.0 | 8.8 | 9.4 | 1.0 | 7.8 | 57 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| A/rrr_tokens/heap | 12m | 0 | ok | 24.2 | 41.80 | 9.9 | 8.1 | 1.7 | 12.0 | 1.0 | 3.4 | 4 | 0 | low 0;high 0;max 18;oom 0;oom_kill 0;oom_group_kill 0 |
| A/rrr_tokens/heap | 12m | 1 | ok | 24.3 | 43.04 | 9.9 | 8.1 | 1.8 | 12.0 | 1.0 | 3.4 | 4 | 0 | low 0;high 0;max 18;oom 0;oom_kill 0;oom_group_kill 0 |
| A/rrr_tokens/mmap | 12m | 0 | ok | 22.0 | 41.15 | 9.9 | 1.0 | 8.9 | 9.3 | 1.0 | 7.8 | 54 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| A/rrr_tokens/mmap | 12m | 1 | ok | 23.2 | 41.09 | 9.9 | 1.0 | 8.9 | 9.5 | 1.0 | 7.8 | 54 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| B/mantis/heap | 48m | 0 | ok | 4.3 | 222.31 | 37.3 | 35.6 | 1.8 | 48.0 | 2.6 | 11.9 | 4 | 0 | low 0;high 0;max 87;oom 0;oom_kill 0;oom_group_kill 0 |
| B/mantis/heap | 48m | 1 | ok | 4.3 | 226.67 | 37.3 | 35.5 | 1.8 | 48.0 | 2.6 | 11.9 | 4 | 0 | low 0;high 0;max 87;oom 0;oom_kill 0;oom_group_kill 0 |
| B/mantis/mmap | 48m | 0 | ok | 4.3 | 223.51 | 37.3 | 2.7 | 34.6 | 37.0 | 2.6 | 33.7 | 191 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| B/mantis/mmap | 48m | 1 | ok | 4.4 | 219.68 | 37.3 | 2.7 | 34.6 | 37.0 | 2.6 | 33.7 | 191 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| B/plain_classes/heap | 48m | 0 | OOM-killed | — | — | — | — | — | — | — | — | None | None | None |
| B/plain_classes/heap | 48m | 1 | OOM-killed | — | — | — | — | — | — | — | — | None | None | None |
| B/plain_classes/mmap | 48m | 0 | ok | 65.3 | 18.92 | 47.9 | 2.0 | 42.2 | 48.0 | 1.9 | 45.3 | 49200 | 655473 | low 0;high 0;max 12642;oom 0;oom_kill 0;oom_group_kill 0 |
| B/plain_classes/mmap | 48m | 1 | ok | 65.0 | 18.82 | 47.9 | 2.0 | 41.7 | 48.0 | 1.9 | 45.2 | 49479 | 654373 | low 0;high 0;max 12615;oom 0;oom_kill 0;oom_group_kill 0 |
| B/plain_tokens/heap | 48m | 0 | OOM-killed | — | — | — | — | — | — | — | — | None | None | None |
| B/plain_tokens/heap | 48m | 1 | OOM-killed | — | — | — | — | — | — | — | — | None | None | None |
| B/plain_tokens/mmap | 48m | 0 | ok | 19.6 | 51.99 | 48.0 | 2.0 | 44.2 | 48.0 | 1.9 | 45.3 | 135846 | 3855360 | low 0;high 0;max 69459;oom 0;oom_kill 0;oom_group_kill 0 |
| B/plain_tokens/mmap | 48m | 1 | ok | 18.3 | 52.82 | 47.8 | 2.0 | 44.3 | 48.0 | 1.9 | 45.3 | 135854 | 3857126 | low 0;high 0;max 69287;oom 0;oom_kill 0;oom_group_kill 0 |
| B/rrr_classes/heap | 48m | 0 | ok | 4.3 | 221.65 | 37.3 | 35.6 | 1.8 | 48.0 | 2.6 | 11.9 | 4 | 0 | low 0;high 0;max 87;oom 0;oom_kill 0;oom_group_kill 0 |
| B/rrr_classes/heap | 48m | 1 | ok | 4.4 | 224.03 | 37.3 | 35.5 | 1.8 | 48.0 | 2.6 | 11.9 | 4 | 0 | low 0;high 0;max 87;oom 0;oom_kill 0;oom_group_kill 0 |
| B/rrr_classes/mmap | 48m | 0 | ok | 4.3 | 218.39 | 37.3 | 2.7 | 34.6 | 37.0 | 2.6 | 33.7 | 187 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| B/rrr_classes/mmap | 48m | 1 | ok | 4.4 | 225.11 | 37.3 | 2.7 | 34.6 | 36.9 | 2.6 | 33.7 | 187 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| B/rrr_tokens/heap | 48m | 0 | ok | 3.6 | 275.53 | 40.0 | 36.7 | 1.8 | 48.0 | 1.2 | 9.0 | 4 | 0 | low 0;high 0;max 109;oom 0;oom_kill 0;oom_group_kill 0 |
| B/rrr_tokens/heap | 48m | 1 | ok | 3.6 | 281.06 | 40.0 | 36.7 | 1.7 | 48.0 | 1.2 | 9.0 | 4 | 0 | low 0;high 0;max 109;oom 0;oom_kill 0;oom_group_kill 0 |
| B/rrr_tokens/mmap | 48m | 0 | ok | 3.8 | 278.02 | 40.0 | 1.4 | 37.1 | 39.8 | 1.2 | 36.2 | 180 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |
| B/rrr_tokens/mmap | 48m | 1 | ok | 3.6 | 276.33 | 40.0 | 1.4 | 37.1 | 39.8 | 1.2 | 36.2 | 180 | 0 | low 0;high 0;max 0;oom 0;oom_kill 0;oom_group_kill 0 |

## Invalid records (harness errors, superseded)

| Run | Phase | FS/arm | Cap | Error |
| --- | --- | --- | --- | --- |
| run1 | capbuild | A/plain_tokens | 64m | harness temporary-file collision (ENOENT); rerun with a unique path |
| run1 | capbuild | A/plain_tokens | 32m | harness temporary-file collision (ENOENT); rerun with a unique path |
| run1 | capbuild | A/plain_classes | 64m | harness temporary-file collision (ENOENT); rerun with a unique path |
| run1 | capbuild | A/plain_classes | 32m | harness temporary-file collision (ENOENT); rerun with a unique path |
| run1 | capbuild | A/rrr_tokens | 64m | harness temporary-file collision (ENOENT); rerun with a unique path |
| run1 | capbuild | A/rrr_tokens | 32m | harness temporary-file collision (ENOENT); rerun with a unique path |
| run1 | capbuild | A/mantis | 64m | harness temporary-file collision (ENOENT); rerun with a unique path |
| run1 | capbuild | A/mantis | 32m | harness temporary-file collision (ENOENT); rerun with a unique path |

Correctness: 208/208 query trials with exact votes; 54/54 with exact cells to the cutoff.
