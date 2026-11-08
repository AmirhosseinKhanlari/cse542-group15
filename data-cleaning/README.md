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
| v2 (from 2026-11-08) | 1,617,519 | Current script: also fixes extractor errors (step 8), corrects the 12-hour clock (step 9) and adds evaluation columns (step 10) |

v1 and v2 have the same 57 features. v2 drops 583 flows, sets 3,005 negative
`Flow IAT Min` values to 0, corrects the timestamps of 37,763 flows in 46 apps,
and adds four metadata columns (`app_group`, `minutes_into_capture`,
`is_fragment`, `after_reboot`); every other value is unchanged. An earlier v2 output from
2026-11-07 lacked the clock fix; no results were produced from it. Models, sorted
Parquet files and app lists built on v1 do not carry over: the experiments check
the sorted file's SHA-256 and reject a mismatch. To reproduce a v1 result, check
out a commit from before this change and re-run the script, or keep a local
copy of the v1 file.

## What comes out

| File | What it is |
|---|---|
| `output/flows_clean.parquet` | 1,617,519 flows (421,923 adware, 1,195,596 benign): 57 features plus label columns (about 150 MB) |
| `output/per_app_summary.csv` | One row per app: rows before/after, rows removed (by reason), gaps clamped, timestamps reordered by the clock fix, minute of the reboot (if any), routine-traffic share, first/last time |
| `output/cleaning_report.md` | Totals, counts per family, every column removed and why |

Loading it:

```python
import pandas as pd
df = pd.read_parquet("output/flows_clean.parquet")
META = ["app_id", "category", "family", "benign_set", "y", "timestamp", "is_routine",
        "app_group", "minutes_into_capture", "is_fragment", "after_reboot"]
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
| `timestamp` | When the flow started (rows are sorted by time within each app). The date is reliable; the time of day may be 12 hours off (step 9) |
| `is_routine` | True for routine phone traffic (DNS etc.; see step 4) |
| `app_group` | The app behind the ID: sample hash for adware, package name for benign. Some benign packages were recorded in two or three benign sets; see step 10 |
| `minutes_into_capture` | Minutes since the app's first flow. **Never a feature**: adware captures run about 4× longer |
| `is_fragment` | True for flows with at most 2 packets (unanswered connection attempts and similar) |
| `after_reboot` | True for flows after the phone rejoined the network mid-capture. **Never a feature**: every adware capture has a reboot, almost no benign capture does; see step 10 |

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

**9. Parses timestamps, corrects the 12-hour clock, and sorts each app's rows by time.**
The CSVs use `dd/mm/YYYY`, which pandas would otherwise misread, and they are
not in time order. The stream replays traffic in time order.

The clock in the CSVs is 12-hour with no AM/PM: hours only ever run from 1 to
12, so 1:05 PM is written `01:05` and 12:05 AM is written `12:05`. Read as a
24-hour clock, a capture that crosses 12 → 1 o'clock jumps back about 12 hours,
and one that crosses midnight jumps forward about 24 hours. Before the fix, 46
captures (10 adware, 36 benign) did this. Their flows were sorted out of order,
and `minutes_into_capture` reached about 1,490 minutes.

`fix_12_hour_clock` corrects each capture separately. Every capture lasts well
under 12 hours, so its flows sit on one stretch of the 12-hour dial: the capture
starts after the largest gap on the dial, and each flow is placed at its
distance from that start. The first flow keeps its written time, or the time 12
hours later if that matches more of the written dates (a capture that crossed
midnight). Captures that don't cross 12 → 1 or midnight are unchanged; 37,763
flows in 46 apps move. Afterwards every capture is under 2 hours except one
benign capture (`com.ogrepixel.warcher`), which really runs about 6 hours with
no gap longer than 7 minutes.

Order and spacing within an app are now correct, and every date is as written.
Whether a capture ran in the morning or afternoon cannot be recovered from the
CSVs, so **only the date is reliable when comparing different captures**. On
any one day, timestamp order mixes morning and afternoon sessions.

**10. Adds evaluation columns (metadata only).** These change no feature. They
make the controlled comparisons in "Known data limitations" simple filters:

- `app_group` gives 1,762 groups for 1,804 app IDs. 39 benign packages appear
  under 81 app IDs across two or three benign sets (different versions of the
  same app). No group spans both classes. Splitting by `app_id` can put two
  versions of one app on both sides of a split; split by `app_group` instead.
  The shared [app-disjoint partitioner](../docs/data/partitioning.md#app-disjoint-partitioning)
  still splits by `app_id`.
- `minutes_into_capture` allows every capture to be cut to a shared time window.
- `is_fragment` marks the 53.7% of flows with at most 2 packets.
- `after_reboot` marks flows after the phone rejoined the network partway
  through the capture. A phone that has just started has no address, so it
  asks for one by DHCP (port 67/68) from `0.0.0.0`; renewals come from the
  phone's `10.42.0.x` address and are ignored. The first such request at least
  2 minutes into the capture counts (`REBOOT_MIN_MINUTES`); earlier ones are the
  phone joining as recording starts (two adware and one benign capture). The
  rule is fixed, not fitted to the data. `per_app_summary.csv` records each
  app's `reboot_minute`. All 104 adware captures have one (median minute 23.8),
  and 11 of 1,700 benign captures do (median minute 9.0); see "Known data
  limitations". In benign captures this may be a Wi-Fi reconnect rather than a
  reboot.

The pipeline's batches use an explicit feature list, and the drift detector's
metadata list excludes these columns, so neither treats them as features.

## Verification (2026-11-07, clock fix 2026-11-08)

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
- **v2 against v1.** v2 is exactly v1 with the 583 rows from step 8 removed,
  `Flow IAT Min` set to 0 on 3,005 rows, and the timestamps of the 46 apps from
  step 9 corrected. Every other app's timestamps are identical, and the number
  of flows on each date is unchanged apart from the removed rows.
- **Labels.** The CSV `Label` column agrees with the folder on every row (for
  example `ADWARE_DOWGIN` in `Adware/Dowgin`, `BENIGN` in `Benign/*`), so labels
  taken from folders lose nothing.
- **Rows removed.** The raw data contains only Protocol 6, 17 and 0. All 11,558
  removed rows are Protocol 0. The infinite value and the negative duration were
  each on one TCP row.
- **Dates.** Day-first is the only valid reading in 771 files. The other 1,033
  are ambiguous, but in every file the parsed dates match the capture date in
  the app ID (`MM_DD_YYYY-…`).
- **Clock.** The raw hours across all 1,629,662 rows take only the values 1–12,
  each about equally often, so the clock is 12-hour (step 9). Before the fix,
  most captures overlapped another capture's time window, as expected if
  morning and afternoon sessions are stacked on top of each other.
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
| Adware (all families) | 104 | 13–16 Jun |
| Benign2017 | 600 | 16–23 Jun |
| Benign2016 | 600 | 30 Jun – 27 Jul |
| Benign2015 | 500 | 4–9 Aug |

Times of day are left out because they may be 12 hours off (step 9). 16 June is
the only day with both classes (38,080 adware and 20,352 benign flows); which
class came first that day is unknown. Each adware family was recorded on one to three of the four adware days.
So `timestamp` is the lab's recording schedule, not when an app or its traffic
appeared in the wild. Consequences:

- Ordering flows by `timestamp` puts all adware first. This is why the
  global-timestamp split has no adware in replay.
- Changes along a timestamp-ordered replay reflect recording sessions and class
  mix. They are not evidence of temporal drift. Within a day, the order of
  captures is not even the recording order, because morning and afternoon
  sessions are mixed.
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

**Recording campaigns differ more than adware does.** An exploratory check
(2026-11-07) trained a Random Forest to separate pairs of groups. It was tested
on apps it never saw in training, and scores are ROC AUC, where 0.5 means no
separation. One seed and 120,000-flow samples were used, so treat differences
of about ±0.02 as noise. The capture-window rows (first 14 minutes, later in a
session) were rerun on 2026-11-08 after the clock fix and came out the same
(0.671 and 0.575).

| Comparison | AUC |
|---|---|
| Adware vs Benign2017 (recorded on adjacent days) | 0.69 |
| Adware vs Benign2017, 16 June only (same day; 10 adware, 31 benign apps) | 0.73 |
| Adware vs Benign2017, first 14 minutes of each capture | 0.67 |
| Adware vs Benign2015 (recorded about 7 weeks apart) | 0.80 |
| Benign2016 apps recorded in early vs late weeks of the same campaign | 0.58 |
| The **same 39 packages** in two benign sets | 0.73–0.83 |

Adware remains separable when the recording day or capture window is held
fixed, so there is a real adware signal. But versions of the same app in two
benign sets are as easy to tell apart as adware is from benign, while day-to-day
drift within one campaign is small. Each recording campaign therefore has its
own signature, whether from the recording setup or from the app version; the
data can't separate the two. Removing the 30 features that best separate the
campaigns lowers both scores together (campaigns 0.77 → 0.67, adware vs
Benign2017 0.69 → 0.63), so dropping features does not fix this. Removing
routine traffic barely changes either score. Compare adware with the benign set
recorded closest in time (Benign2017), and report a benign-versus-benign
baseline next to any adware result.

**Half of all flows are fragments.** 53–54% of flows in every group have at most
2 packets (`is_fragment`). Every flow that is identical across classes has 1–4
packets; most are TCP attempts with no reply (2 packets out, none back) or a
single exchange. Restricting to flows with 3 or more packets raises adware vs
Benign2017 from 0.69 to 0.735.

**Adware captures include a reboot; benign captures almost never do.** The
classes were recorded differently. A typical adware capture runs about 24
minutes, then the phone restarts, and recording continues for about 24 more
minutes (median capture 47 minutes; the reboot comes between minute 2.4 and
32.7). The restart is inferred from the traffic, not recorded: the phone asks
for a new address from `0.0.0.0` after a quiet spell. Benign apps get a single
session of 11–14 minutes, and only 11 of 1,700 benign captures rejoin the
network mid-capture. The reboot shows in
the traffic: a typical adware capture has about 74 flows in the 4 minutes
before it, 15 in the last minute, then about 200 in the first minute after, as
the phone's own services reconnect. 51% of adware flows come after the reboot,
and they are labelled adware although some of them are the phone starting up.
They differ only mildly from earlier adware flows (AUC 0.567 on unseen apps,
2026-11-08), so the reboot doesn't dominate the features, but benign traffic
has no counterpart to them.

Because of the longer captures, a typical adware app contributes about 6 times
more flows than a benign app (median 3,582 vs 575), so flow-level scores weight
each adware app far more heavily than each benign app (adware is 26% of all
flows from 6% of the apps). For controlled comparisons, use flows with
`after_reboot == False`, optionally cut to a shared window with
`minutes_into_capture`, rather than capping flows per app. The first 14 minutes
are before the reboot in 103 of 104 adware captures (the exception is a
16-minute Gooligan capture that reboots at minute 2.4), and the first 20 minutes
in 102. Flows from later in a session are only mildly different (AUC 0.575).
This largely measures the same thing as the reboot figure above: 86% of adware
flows after minute 14 come after the reboot.

**TCP flag features are unreliable.** The extractor's flag "counts" (`FIN`,
`SYN`, `PSH`, `ACK`, `URG Flag Count`) are only ever 0 or 1, so they record
presence, not counts. `URG Flag Count` is set on 27–30% of TCP flows in every
group, though real traffic almost never uses the URG flag. 89% of TCP flows
have neither SYN nor FIN, and `Fwd PSH Flags` is an exact copy of
`SYN Flag Count` (step 6). Which flag columns are wrong can't be told without
the PCAPs, so treat all five as suspect and check that results don't depend
on them. They are kept for now because dropping a feature changes the
pipeline's feature list and invalidates trained models; see the
[next steps](../docs/plans/next-steps.md). Flow duration is also capped at
120 seconds by the extractor, so longer connections are split into several
flows (0.12% of flows reach the cap).

## Not done here (next steps)

- **Train/test splits.** This script does not split apps. The [app-disjoint partitioner](../docs/data/partitioning.md#app-disjoint-partitioning) keeps apps separate; five agreed seen/unseen family splits remain future work.
- **Cap flows per app.** One app has over 20,000 flows. Prefer a shared capture
  window (`minutes_into_capture`) over a flow cap; the window length is still to
  decide.
- **Split by `app_group`.** The app-disjoint partitioner still splits by `app_id`.
- **Anything fitted to data** (drift-score bins, scaling) must be fitted on
  training apps only, after the split.
