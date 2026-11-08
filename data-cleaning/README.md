# Data cleaning: CIC-AndMal2017 (Adware + Benign)

This folder turns the 1,804 raw CICFlowMeter CSVs into **one clean file** the
rest of the project loads: `output/flows_clean.parquet`.

The cleaned Parquet is Git-ignored, so it may not be present in a fresh checkout. Obtain it from a teammate or generate it from the source ZIPs; rerun only when needed.

## How to run it

From the repository root, with both ZIPs in `DATA_DIR`:

```sh
python3 -m pip install -r requirements.txt
python3 data-cleaning/clean_data.py --data-dir DATA_DIR --out-dir data-cleaning/output
```

For example, use `--data-dir .` if the ZIPs are in the repository root. The script writes the output files to the chosen directory; choose an empty directory if you need to preserve previous reports.

`--data-dir` is the folder holding `Adware-CSVs.zip` and `Benign-CSVs.zip`.
The script reads the CSVs straight out of the zips. It takes about 1–3 minutes
and needs about 1–2 GB of free memory.

### Dataset versions

| Version | Flows | Used by |
|---|---|---|
| v1 (until 2026-11-07) | 1,618,102 | Every result in `docs/developer/` dated 2026-11-02 to 11-04 |
| v2 (from 2026-11-07) | 1,617,519 | Current script: also fixes extractor errors (step 8) |

v1 and v2 have the same columns. v2 drops 583 flows and sets 3,005 negative
`Flow IAT Min` values to 0; every other value is unchanged. Models, sorted
Parquet files and app lists built on v1 do not carry over: the experiments check
the sorted file's SHA-256 and reject a mismatch. To reproduce a v1 result, check
out a commit from before this change and re-run the script, or keep a local
copy of the v1 file.

## What comes out

| File | What it is |
|---|---|
| `output/flows_clean.parquet` | 1,617,519 flows (421,923 adware, 1,195,596 benign): 57 features plus label columns (about 150 MB) |
| `output/per_app_summary.csv` | One row per app: rows before/after, rows removed (by reason), gaps clamped, routine-traffic share, first/last time |
| `output/cleaning_report.md` | Totals, counts per family, every column removed and why |

Loading it:

```python
import pandas as pd
df = pd.read_parquet("output/flows_clean.parquet")
META = ["app_id", "category", "family", "benign_set", "y", "timestamp", "is_routine"]
features = [c for c in df.columns if c not in META]   # the 57 feature columns
X, y = df[features], df["y"]                          # y: 1 = adware, 0 = benign
```

Label and metadata columns (never use these as features):

| Column | Meaning |
|---|---|
| `app_id` | Which app (one CSV = one app). **Use this to split train/test** |
| `category` | Adware or Benign |
| `family` | Adware family (Dowgin, Ewind, …), or "Benign" |
| `benign_set` | Benign2015 / 2016 / 2017 (empty for adware) |
| `y` | 1 = adware, 0 = benign |
| `timestamp` | When the flow started (rows are sorted by time within each app) |
| `is_routine` | True for routine phone traffic (DNS etc.; see step 4) |

## What the script does, and why

**1. Fixes column names.** 70 of the 85 column names start with a space
(`" Flow Duration"`), which breaks `df["Flow Duration"]`. Names are stripped.

**2. Removes rows that aren't real app traffic (11,558 rows).** Rows with
`Protocol = 0` are network housekeeping packets (ARP) that the tool misread as
normal traffic. Only TCP (6) and UDP (17) are kept.

**3. Removes broken rows (2 rows).** One row had an infinite value and one had a
negative flow duration. Scikit-learn refuses infinite values.

**4. Marks routine phone traffic (`is_routine`), without removing it.** Labels
come per app, so DNS lookups and similar background traffic recorded while an
adware app ran are labelled adware. A flow is marked routine if it uses a
well-known service port (53 DNS, 67/68 DHCP, 123 NTP, 137/138 NetBIOS, 1900
SSDP, 5353 mDNS), talks to the lab router (`10.42.0.1`, found from the DNS
traffic), or goes to a multicast/broadcast address. About 21% of adware and 19%
of benign flows are routine. Google traffic is **not** marked, because ad
libraries use Google's servers. For the filtered experiment, use
`df[~df["is_routine"]]`.

**5. Removes columns that identify the app (7 columns).** Flow ID, IPs, ports,
the raw timestamp and the text label. Each app was recorded in its own session,
so these act like a fingerprint: the model would learn "this IP = Dowgin"
instead of adware behaviour. The timestamp is kept separately as `timestamp`
for ordering only.

**6. Removes duplicate columns (9 columns).** These are exact copies of other
columns (e.g. every "Subflow" column equals its "Total" column, and
Packet Length Variance is Packet Length Std squared). The script checks they
really match on every run and reports any mismatch. Duplicates would give the
drift alarm extra chances to fire on the same information.

**7. Removes columns that never change (12 columns).** They are the same value
in every row of the dataset, so they carry no information.

**8. Fixes extractor errors (583 rows removed, 3,005 values clamped).**
CICFlowMeter writes some impossible negative values. The script applies two fixed
rules, set in `EXTRACTOR_ERROR_RULES` and `CLAMP_AT_ZERO`. They don't depend on
the data, so applying them before splitting leaks nothing:

- **Removes** flows with `Fwd Header Length` < 0, `Bwd Header Length` < 0 or
  `min_seg_size_forward` < -1 (583 flows: 546 benign, 37 adware, all UDP). The
  values go as low as -2.2×10¹¹, which looks like integer overflow, and the real
  value can't be worked out from the other columns.
- **Sets negative `Flow IAT Min` to 0** and keeps the flow (3,005 flows). This is
  the smallest gap between two packets of a flow. Almost all of these were -1 to
  -5 µs on long TCP flows: two nearly simultaneous packets whose timestamps came
  out slightly out of order. The extractor computed `Flow IAT Mean` and
  `Flow IAT Std` from the same gaps and they are left as they are; a few
  microseconds make no meaningful difference on flows this long.

The problem flows were spread across 1,387 of the 1,804 apps (at most 2.2% of
any one app), so they were not an app fingerprint.

The remaining negatives are all -1 "not applicable" markers and are kept:

| Column | Rows at -1 | Meaning |
|---|---|---|
| `Init_Win_bytes_forward` | 340,307 | Exactly the UDP flows |
| `Init_Win_bytes_backward` | 792,534 | All UDP flows plus TCP flows with no backward packets |
| `min_seg_size_forward` | 88 | No segment size recorded |

The cleaning report lists the counts on every run, and the per-app summary
records each app's removed and clamped rows.

**9. Parses timestamps as day/month/year and sorts each app's rows by time.**
The CSVs use `dd/mm/YYYY`, which pandas would otherwise misread, and they are
not in time order. The stream replays traffic in time order.

## Verification (2026-11-07)

The cleaning was checked against the raw ZIPs, whose MD5 checksums match the
published `.md5` files:

- **Reproducible.** Re-running the v1 script under pandas 3 reproduced
  `per_app_summary.csv` and the report exactly, apart from the runtime line.
  `flows_clean.parquet` matched apart from two differences that come from the
  library version: timestamp precision (pandas 3 writes microseconds, earlier
  versions nanoseconds), and 159 values in `Flow IAT Mean`, `Fwd IAT Mean` and
  `Bwd IAT Mean` that differ by one float32 rounding step (relative difference
  about 10⁻⁷). Two runs with the same library versions produce byte-identical
  files.
- **v2 against v1.** v2 is exactly v1 with the 583 rows from step 8 removed and
  `Flow IAT Min` set to 0 on 3,005 rows. No other value changed.
- **Labels.** The CSV `Label` column agrees with the folder on every row (for
  example `ADWARE_DOWGIN` in `Adware/Dowgin`, `BENIGN` in `Benign/*`), so labels
  taken from folders lose nothing.
- **Rows removed.** The raw data contains only Protocol 6, 17 and 0. All 11,558
  removed rows are Protocol 0. The infinite value and the negative duration were
  each on one TCP row.
- **Dates.** Day-first is the only valid reading in 771 files. The other 1,033
  are ambiguous, but in every file the parsed dates match the capture date in
  the app ID (`MM_DD_YYYY-…`).
- **Routine flag.** `10.42.0.1` is the main DNS server in 1,803 of 1,804
  captures. The exception uses `8.8.8.8`, and its DNS is still flagged by port 53.
  Every device is on `10.42.0.x`.
- **Raw duplicates.** No raw row is an exact duplicate. After the identifying
  columns are dropped, 2,815 rows (0.17%) become identical to another row of the
  same app at the same second. They are left in.

## Known data limitations

**Capture date follows the class.** All adware was recorded before almost all
benign traffic, and the benign sets were recorded in reverse order of app age:

| Group | Apps | Capture dates (2017) |
|---|---|---|
| Adware (all families) | 104 | 13 Jun 01:00 – 16 Jun 12:52 |
| Benign2017 | 600 | 16 Jun 03:55 – 23 Jun 12:59 |
| Benign2016 | 600 | 30 Jun 04:51 – 27 Jul 09:11 |
| Benign2015 | 500 | 4 Aug 01:00 – 9 Aug 12:57 |

16 June is the only day with both classes (38,080 adware and 20,352 benign
flows). Each adware family was recorded on one to three of the four adware days.
So `timestamp` is the lab's recording schedule, not when an app or its traffic
appeared in the wild. Consequences:

- Ordering flows by `timestamp` puts all adware first. This is why the
  global-timestamp split has no adware in replay.
- Changes along a timestamp-ordered replay reflect recording sessions and class
  mix. They are not evidence of temporal drift.
- A model can partly learn which recording session a flow came from (for
  example network conditions on that day) rather than adware behavior. Flows
  from 16 June allow a same-day comparison of the two classes. `benign_set`
  (2015/2016/2017 app versions) is a benign-only way to look at app age.

See [data and partitioning](../docs/data/partitioning.md#capture-schedule) for
how this affects splits.

**Some flows are identical across classes.** 69,280 flows (4.28%) have a feature
vector that also occurs in the other class, so no classifier can get all of them
right. Only 8.3% of those flows are flagged `is_routine`, so filtering routine
traffic removes little of this label noise.

**Busy apps dominate some families.** Flows per app range from 107 to 20,306
(median 592). Three Gooligan apps provide 52% of Gooligan's flows.

## Not done here (next steps)

- **Train/test splits.** This script does not split apps. The [app-disjoint partitioner](../docs/data/partitioning.md#app-disjoint-partitioning) keeps apps separate; five agreed seen/unseen family splits remain future work.
- **Cap flows per app.** One app has over 20,000 flows; cap it when building
  splits so a few busy apps don't dominate (cap value still to decide).
- **Anything fitted to data** (drift-score bins, scaling) must be fitted on
  training apps only, after the split.
