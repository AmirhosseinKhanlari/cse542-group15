# Data cleaning: CIC-AndMal2017 (Adware + Benign)

This folder turns the 1,804 raw CICFlowMeter CSVs into **one clean file** the
rest of the project loads: `output/flows_clean.parquet`.

The cleaned Parquet is Git-ignored, so it may not be present in a fresh checkout. Obtain it from a teammate or generate it from the source ZIPs; rerun only when needed.

## How to run it

From the repository root, with both ZIPs in `DATA_DIR`:

```sh
uv sync --frozen      # from the repository root (core dependencies include pandas, numpy, pyarrow)
python3 data-cleaning/clean_data.py --data-dir DATA_DIR --out-dir data-cleaning/output
```

For example, use `--data-dir .` if the ZIPs are in the repository root. The script writes the output files to the chosen directory; choose an empty directory if you need to preserve previous reports.

`--data-dir` is the folder holding `Adware-CSVs.zip` and `Benign-CSVs.zip`.
The script reads the CSVs straight out of the zips. It takes about 2–3 minutes
and needs about 1–2 GB of free memory.

## What comes out

| File | What it is |
|---|---|
| `output/flows_clean.parquet` | 1,618,102 flows: 57 features plus label columns (about 150 MB) |
| `output/per_app_summary.csv` | One row per app: rows before/after, rows removed, routine-traffic share, first/last time |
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

**8. Keeps the -1 values.** Columns like `Init_Win_bytes_backward` use -1 to
mean "not applicable" (e.g. UDP flows). That is real information, so it's left
as-is.

**9. Parses timestamps as day/month/year and sorts each app's rows by time.**
The CSVs use `dd/mm/YYYY`, which pandas would otherwise misread, and they are
not in time order. The stream replays traffic in time order.

## Not done here (next steps)

- **Train/test splits.** This script does not split apps. The [app-disjoint partitioner](../docs/data/partitioning.md#app-disjoint-partitioning) keeps apps separate; five agreed seen/unseen family splits remain future work.
- **Cap flows per app.** One app has over 20,000 flows; cap it when building
  splits so a few busy apps don't dominate (cap value still to decide).
- **Anything fitted to data** (drift-score bins, scaling) must be fitted on
  training apps only, after the split.
