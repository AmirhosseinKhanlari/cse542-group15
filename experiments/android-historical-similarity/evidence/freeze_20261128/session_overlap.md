# Recording-session overlap in the Android pilot

The pilot compares each held-out capture with references in the other outer folds. The detector-calibration and replay rows describe capture metadata relative to the training apps. No flows or predictions enter these tables.

## Recording dates and nearest starts

Among adware captures with a same-family reference, the gap is the minimum absolute difference between written start times (date plus time modulo 12 h). It is not elapsed time between sessions. Replay is shown for context only.

| Population | Adware with same-family ref | Same calendar day | Median h (nearest start) | Quartiles (linear) |
|---|---:|---:|---:|---|
| pilot_outer_heldout_vs_other_folds | 32 | 28 | 1.44 | 1.00 / 1.44 / 2.68 |
| detector_calibration_vs_training | 25 | 21 | 2.57 | 1.10 / 2.57 / 7.22 |
| replay_known_family_vs_training | 18 | 18 | 1.82 | 0.93 / 1.82 / 4.40 |

## Reference availability under time-window exclusion

W is measured between capture intervals: exclude a reference if **any** possible AM/PM placement is within W minutes. `none` keeps all references; `0min` excludes overlapping or touching intervals. The last two columns count excluded adware / benign references per query.

| W | Population | Same-family left mean (min-max) | Zero left | Excl. per adware q (ad/ben) | Excl. per benign q (ad/ben) |
|---|---|---|---:|---|---|
| none | pilot | 2.38 (1-4) | 0/32 | 0.00 / 0.00 | 0.000 / 0.00 |
| none | detector_calibration | 3.44 (2-5) | 0/25 | 0.00 / 0.00 | 0.000 / 0.00 |
| 0min | pilot | 2.38 (1-4) | 0/32 | 0.88 / 0.06 | 0.004 / 0.54 |
| 0min | detector_calibration | 3.40 (2-5) | 0/25 | 0.76 / 0.00 | 0.005 / 0.74 |
| 30min | pilot | 1.75 (0-3) | 5/32 | 2.00 / 0.16 | 0.009 / 2.46 |
| 30min | detector_calibration | 3.12 (2-5) | 0/25 | 1.36 / 0.00 | 0.007 / 3.08 |
| 120min | pilot | 1.31 (0-3) | 6/32 | 4.19 / 0.44 | 0.026 / 8.59 |
| 120min | detector_calibration | 2.28 (1-4) | 0/25 | 4.60 / 0.12 | 0.014 / 10.87 |
| 360min | pilot | 0.31 (0-3) | 24/32 | 9.38 / 1.09 | 0.064 / 26.82 |
| 360min | detector_calibration | 0.68 (0-2) | 15/25 | 12.20 / 0.72 | 0.075 / 34.47 |

## Interpretation

Same-family captures often share a recording date. A two-hour exclusion removes nearby references, but captures from one recording stream can be farther apart. No device or session ID establishes whether the remaining references are independent. The pilot therefore cannot separate family behaviour from recording conditions. These counts do not measure a change in predictive performance.

Clock-corrected capture summary: `git:f86f66c:data-cleaning/output/per_app_summary.csv`; SHA-256 `3b8d53098b95f8a493597e272c3c5b2c780b598442fb3600871211e5b5740f30`.
