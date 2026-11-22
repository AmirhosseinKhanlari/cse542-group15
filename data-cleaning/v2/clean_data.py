"""
Clean the CIC-AndMal2017 network-flow CSVs (Adware + Benign) for the
CSE 542 Group 15 drift project.

Usage (from this folder):
    python clean_data.py --data-dir "../CIC-AndMal2017" --out-dir output_v2_dev

--data-dir is the folder holding Adware-CSVs.zip and Benign-CSVs.zip.
The CSVs are read straight from the zip files; nothing needs unzipping.

Output (in --out-dir):
    flows_clean.parquet   one row per network flow, cleaned
    per_app_summary.csv   one row per app: rows before/after, routine share, dates
    cleaning_report.md    what was removed and why, with counts

Development export: reserved captures are skipped before their CSV is opened.
"""

import argparse
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings (each one is explained in README.md)
# ---------------------------------------------------------------------------

# Columns that identify a specific connection or app rather than describing
# its behaviour. Used for labels and the routine-traffic flag, then dropped.
ID_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Timestamp",
    "Label",
]

# Columns that are exact copies of another column (checked on every run).
# key = column to drop, value = the column it duplicates.
DUPLICATE_COLUMNS = {
    "Fwd Header Length.1": "Fwd Header Length",  # listed twice in the CSV header
    "Subflow Fwd Packets": "Total Fwd Packets",
    "Subflow Fwd Bytes": "Total Length of Fwd Packets",
    "Subflow Bwd Packets": "Total Backward Packets",
    "Subflow Bwd Bytes": "Total Length of Bwd Packets",
    "Avg Fwd Segment Size": "Fwd Packet Length Mean",
    "Avg Bwd Segment Size": "Bwd Packet Length Mean",
    "Fwd PSH Flags": "SYN Flag Count",  # extractor bug: same values
}
# Packet Length Variance is always Packet Length Std squared, so it is dropped too.
SQUARE_COLUMNS = {"Packet Length Variance": "Packet Length Std"}

# Routine phone traffic (see README): well-known service ports, the lab's
# router, and multicast/broadcast addresses.
ROUTINE_PORTS = {53, 67, 68, 123, 137, 138, 1900, 5353}
LAB_ROUTER_IP = "10.42.0.1"  # found in the data: almost all DNS goes here
MULTICAST_OR_BROADCAST = re.compile(r"^(?:22[4-9]|23\d)\.|\.255$")

# Reboot marker (see README step 10). A phone that has just started or rejoined
# the network has no address yet, so it asks for one by DHCP from 0.0.0.0.
# Renewals come from the phone's 10.42.0.x address and are ignored. A request in
# the first minutes is the phone joining as recording starts, not a reboot.
DHCP_PORTS = {67, 68}
UNASSIGNED_IP = "0.0.0.0"
REBOOT_MIN_MINUTES = 2

TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M:%S"  # day/month/year, as in the CSVs
# The CSV clock is 12-hour with no AM/PM: hours run 1-12, so 13:05 is written
# 01:05 and 00:05 is written 12:05. See fix_12_hour_clock.
HALF_DAY = pd.Timedelta(hours=12)

# Extractor (CICFlowMeter) errors. These are fixed rules, not fitted to the data.
# A row is dropped if a column is below its bound: these values are integer
# overflows (down to about -2e11) and can't be recovered. All affected flows are UDP.
# -1 in min_seg_size_forward is kept as a "not applicable" marker.
EXTRACTOR_ERROR_RULES = {
    "Fwd Header Length": 0,
    "Bwd Header Length": 0,
    "min_seg_size_forward": -1,
}
# A negative gap between packets is timestamp jitter (almost all -1 to -5 us),
# so these are raised to 0: the packets arrived at essentially the same moment.
CLAMP_AT_ZERO = ["Flow IAT Min"]

# Label and metadata columns: never features. The last four are evaluation
# columns that make controlled comparisons possible (see README, "Evaluation columns").
META_COLUMNS = [
    "app_id",
    "category",
    "family",
    "benign_set",
    "y",
    "timestamp",
    "is_routine",
    "app_group",
    "minutes_into_capture",
    "is_fragment",
    "after_reboot",
]
FRAGMENT_MAX_PACKETS = 2  # flows with this many packets or fewer carry little behaviour
# App ID prefixes before the package name, e.g. "06_16_2017-be-20170216-apps-",
# "08_04_2017-be-2015-OK-1-", "07_01_2017-be-2016-".
_APP_PREFIX = re.compile(r"^\d\d_\d\d_\d{4}-(?:ad|be)-")
_BENIGN_SET_PREFIX = re.compile(r"^(?:\d{8}-apps-|20\d\d-OK-(?:\d+-)?|20\d\d-)")
_SAMPLE_HASH = re.compile(r"[0-9a-f]{32,64}")


def read_one(zf, member):
    """Read one app's CSV and attach app, family and label information."""
    df = pd.read_csv(zf.open(member), low_memory=False)
    df.columns = [c.strip() for c in df.columns]  # 70 of 85 names start with a space
    parts = member.split("/")
    category, group = parts[-3], parts[-2]  # e.g. Adware/Dowgin, Benign/Benign2017
    df.insert(0, "app_id", Path(member).name.replace(".pcap_ISCX.csv", ""))
    df.insert(1, "category", category)
    df.insert(2, "family", group if category == "Adware" else "Benign")
    df.insert(3, "benign_set", group if category == "Benign" else "")
    df.insert(4, "y", 1 if category == "Adware" else 0)
    return df


def routine_mask(df):
    """True for routine phone traffic (DNS, discovery, router, multicast...)."""
    sport = pd.to_numeric(df["Source Port"], errors="coerce")
    dport = pd.to_numeric(df["Destination Port"], errors="coerce")
    by_port = sport.isin(ROUTINE_PORTS) | dport.isin(ROUTINE_PORTS)
    src, dst = df["Source IP"].astype(str), df["Destination IP"].astype(str)
    router = (src == LAB_ROUTER_IP) | (dst == LAB_ROUTER_IP)
    group_addr = dst.str.contains(MULTICAST_OR_BROADCAST)
    return by_port | router | group_addr


def reboot_time(df):
    """When the phone rejoined the network mid-capture, or NaT if it never did.

    The first DHCP flow sent from 0.0.0.0 at least REBOOT_MIN_MINUTES after the
    capture's first flow. Needs Source IP, both port columns and `timestamp`.
    """
    sport = pd.to_numeric(df["Source Port"], errors="coerce")
    dport = pd.to_numeric(df["Destination Port"], errors="coerce")
    request = (sport.isin(DHCP_PORTS) | dport.isin(DHCP_PORTS)) & (
        df["Source IP"].astype(str) == UNASSIGNED_IP
    )
    earliest = df["timestamp"].min() + pd.Timedelta(minutes=REBOOT_MIN_MINUTES)
    times = df.loc[request & (df["timestamp"] >= earliest), "timestamp"]
    return times.min() if len(times) else pd.NaT


def fix_12_hour_clock(ts):
    """Put one capture's timestamps back in true order on a 12-hour clock.

    `ts` holds the written times parsed as 24-hour, so hour 12 reads as noon and
    1-11 as morning. A capture lasts well under 12 hours, so its flows lie on one
    stretch of the 12-hour dial: the capture starts after the largest gap on the
    dial, and each flow is placed at its distance from that start.

    The first flow keeps its written reading, or the reading 12 hours later when
    that matches more of the written dates (a capture that crossed midnight).
    Captures that don't cross 12 -> 1 or midnight come back unchanged. AM vs PM
    of the start itself stays unknown, so across captures only the date is reliable.

    Returns (fixed_ts, flows_changed).
    """
    if len(ts) == 0:
        return ts, 0
    # Seconds since midnight of the first date, with the written hour 12 read as 0.
    morning = ts - (ts.dt.hour == 12).astype(int) * HALF_DAY
    sec = ((morning - morning.min().normalize()) // pd.Timedelta(seconds=1)).to_numpy()
    half = int(HALF_DAY.total_seconds())
    dial = np.unique(sec % half)
    gaps = np.diff(np.append(dial, dial[0] + half))
    start = dial[(int(np.argmax(gaps)) + 1) % len(dial)]
    offset = pd.to_timedelta((sec - start) % half, unit="s")
    first = ts[sec % half == start].min()  # written reading of the first flow
    fixed = None
    for anchor in (first, first + HALF_DAY):
        candidate = pd.Series(anchor + offset, index=ts.index).astype(ts.dtype)
        dates_match = int((candidate.dt.date == ts.dt.date).sum())
        if fixed is None or dates_match > best:
            fixed, best = candidate, dates_match
    return fixed, int((fixed != ts).sum())


def fix_extractor_errors(df):
    """Drop rows with unrecoverable extractor values, then clamp negative gaps to 0.

    Returns (fixed_df, rows_dropped, rows_clamped). A row that would be both
    dropped and clamped counts only as dropped.
    """
    bad = pd.Series(False, index=df.index)
    for col, bound in EXTRACTOR_ERROR_RULES.items():
        bad |= df[col] < bound
    df = df[~bad].copy()
    clamped = pd.Series(False, index=df.index)
    for col in CLAMP_AT_ZERO:
        neg = df[col] < 0
        clamped |= neg
        df.loc[neg, col] = 0
    return df, int(bad.sum()), int(clamped.sum())


def app_group(app_id):
    """The app behind an app ID: the sample hash for adware, the package name for benign.

    Several benign packages were recorded in more than one benign set (different
    versions), so splits should keep each group on one side.
    """
    rest = _APP_PREFIX.sub("", app_id)
    sample = _SAMPLE_HASH.search(rest)
    return sample.group(0) if sample else _BENIGN_SET_PREFIX.sub("", rest)


def add_evaluation_columns(df, reboot_at=pd.NaT):
    """Add app_group, minutes_into_capture, is_fragment and after_reboot to one app's flows.

    `reboot_at` comes from reboot_time; NaT (no reboot) marks every flow False.
    """
    df = df.copy()
    df["app_group"] = df["app_id"].map(app_group)
    start = df["timestamp"].min()
    df["minutes_into_capture"] = (
        (df["timestamp"] - start).dt.total_seconds() / 60
    ).astype("float32")
    packets = df["Total Fwd Packets"] + df["Total Backward Packets"]
    df["is_fragment"] = packets <= FRAGMENT_MAX_PACKETS
    df["after_reboot"] = df["timestamp"] >= reboot_at if pd.notna(reboot_at) else False
    return df


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data-dir",
        required=True,
        help="folder with Adware-CSVs.zip and Benign-CSVs.zip",
    )
    ap.add_argument("--out-dir", required=True, help="new directory for the development-only v2 output")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    manifest = Path(__file__).resolve().parents[2] / 'splits' / 'app_groups_v3.json'
    reserved = set(json.loads(manifest.read_text())['groups']['final_test'])
    if not reserved:
        raise ValueError('missing final-test reserve')
    out_dir.mkdir(parents=True, exist_ok=False)
    t0 = time.time()

    stats = dict(
        files=0, raw=0, proto0=0, bad_values=0, neg_duration=0,
        extractor_error=0, iat_clamped=0, clock_fixed=0, clock_fixed_apps=0,
    )
    dup_mismatch = {c: 0 for c in list(DUPLICATE_COLUMNS) + list(SQUARE_COLUMNS)}
    app_rows, parts = [], []

    for zname in ["Adware-CSVs.zip", "Benign-CSVs.zip"]:
        with zipfile.ZipFile(data_dir / zname) as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".csv"):
                    continue
                if Path(member).name.removesuffix('.pcap_ISCX.csv') in reserved:
                    continue
                df = read_one(zf, member)
                stats["files"] += 1
                raw = len(df)
                stats["raw"] += raw

                # 1. Drop non-IP rows (ARP frames the extractor misread as IP).
                proto = pd.to_numeric(df["Protocol"], errors="coerce")
                keep = proto.isin([6, 17])  # TCP or UDP
                n_proto0 = int((~keep).sum())
                df = df[keep]

                # 2. Check the duplicate columns really are duplicates.
                for col, twin in DUPLICATE_COLUMNS.items():
                    a = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
                    b = pd.to_numeric(df[twin], errors="coerce").to_numpy(float)
                    dup_mismatch[col] += int((~np.isclose(a, b, equal_nan=True)).sum())
                for col, base in SQUARE_COLUMNS.items():
                    a = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
                    b = pd.to_numeric(df[base], errors="coerce").to_numpy(float)
                    dup_mismatch[col] += int(
                        (
                            ~np.isclose(a, b * b, rtol=1e-3, atol=1e-3, equal_nan=True)
                        ).sum()
                    )

                # 3. Flag routine traffic and parse timestamps (needs IP/port/time columns).
                #    The written clock is 12-hour, so each capture is unwrapped.
                df["is_routine"] = routine_mask(df)
                df["timestamp"], n_clock = fix_12_hour_clock(
                    pd.to_datetime(df["Timestamp"], format=TIMESTAMP_FORMAT)
                )
                stats["clock_fixed"] += n_clock
                stats["clock_fixed_apps"] += int(n_clock > 0)
                reboot_at = reboot_time(df)  # needs the IP/port columns dropped in step 4

                # 4. Drop identifying columns and duplicates; make features numeric.
                df = df.drop(
                    columns=ID_COLUMNS + list(DUPLICATE_COLUMNS) + list(SQUARE_COLUMNS)
                )
                feats = [c for c in df.columns if c not in META_COLUMNS]
                df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")

                # 5. Drop rows with infinite/missing values or a negative duration.
                vals = df[feats].to_numpy(float)
                bad = ~np.isfinite(vals).all(axis=1)
                neg_dur = (df["Flow Duration"] < 0).to_numpy() & ~bad
                stats["bad_values"] += int(bad.sum())
                stats["neg_duration"] += int(neg_dur.sum())
                df = df[~(bad | neg_dur)]

                # 6. Fix extractor errors: drop overflowed header/segment values,
                #    clamp negative packet gaps to 0.
                df, n_extractor, n_clamped = fix_extractor_errors(df)
                stats["extractor_error"] += n_extractor
                stats["iat_clamped"] += n_clamped

                # 7. Sort each app's flows by time (the CSVs are not in time order).
                df = df.sort_values("timestamp", kind="stable")
                df[feats] = df[feats].astype("float32")
                df["Protocol"] = df["Protocol"].astype("int8")

                # 8. Add evaluation columns (metadata, not features).
                df = add_evaluation_columns(df, reboot_at)

                stats["proto0"] += n_proto0
                app_rows.append(
                    dict(
                        app_id=df["app_id"].iat[0] if len(df) else Path(member).stem,
                        category=member.split("/")[-3],
                        family_or_set=member.split("/")[-2],
                        rows_raw=raw,
                        rows_clean=len(df),
                        dropped_non_ip=n_proto0,
                        dropped_bad_values=int(bad.sum() + neg_dur.sum()),
                        dropped_extractor_error=n_extractor,
                        clamped_iat_min=n_clamped,
                        timestamps_reordered=n_clock,
                        reboot_minute=round(
                            (reboot_at - df["timestamp"].min()).total_seconds() / 60, 2
                        )
                        if pd.notna(reboot_at) and len(df)
                        else float("nan"),
                        routine_share=round(float(df["is_routine"].mean()), 4)
                        if len(df)
                        else 0.0,
                        first_time=df["timestamp"].min(),
                        last_time=df["timestamp"].max(),
                    )
                )
                parts.append(df)
                if stats["files"] % 200 == 0:
                    print(
                        f"  {stats['files']:,} files read ({(time.time() - t0) / 60:.1f} min)",
                        flush=True,
                    )

    flows = pd.concat(parts, ignore_index=True)
    del parts
    for c in ["app_id", "category", "family", "benign_set", "app_group"]:
        flows[c] = flows[c].astype("category")
    flows["y"] = flows["y"].astype("int8")

    # 9. Drop columns that never change anywhere in the data (no information).
    meta = META_COLUMNS
    feats = [c for c in flows.columns if c not in meta]
    constant = [c for c in feats if flows[c].min() == flows[c].max()]
    flows = flows.drop(columns=constant)
    feats = [c for c in feats if c not in constant]

    flows.to_parquet(out_dir / "flows_clean.parquet", index=False)
    summary = pd.DataFrame(app_rows)
    summary.to_csv(out_dir / "per_app_summary.csv", index=False)

    # ---- Report ----
    minutes = (time.time() - t0) / 60
    by_class = flows.groupby("category", observed=True).agg(
        apps=("app_id", "nunique"),
        flows=("y", "size"),
        routine_share=("is_routine", "mean"),
    )
    by_family = (
        flows[flows["y"] == 1]
        .groupby("family", observed=True)
        .agg(
            apps=("app_id", "nunique"),
            flows=("y", "size"),
            routine_share=("is_routine", "mean"),
        )
    )
    # Negative values per column: how many are exactly -1, and how many are lower.
    neg_cols = {
        c: (int((flows[c] == -1).sum()), int((flows[c] < -1).sum()), float(flows[c].min()))
        for c in feats
        if (flows[c] < 0).any()
    }
    L = []
    L.append("# Cleaning report\n")
    L.append(f"Generated by `clean_data.py` in {minutes:.1f} minutes.\n")
    L.append("## Totals\n")
    L.append(f"- Files read: {stats['files']:,}")
    L.append(f"- Flows before cleaning: {stats['raw']:,}")
    L.append(
        f"- Removed, not TCP/UDP (misread ARP frames, Protocol 0): {stats['proto0']:,}"
    )
    L.append(f"- Removed, infinite or missing values: {stats['bad_values']:,}")
    L.append(f"- Removed, negative flow duration: {stats['neg_duration']:,}")
    L.append(
        "- Removed, extractor overflow in header length / segment size: "
        f"{stats['extractor_error']:,}"
    )
    L.append(f"- Clamped to 0 (kept), negative Flow IAT Min: {stats['iat_clamped']:,}")
    L.append(
        "- Timestamps moved by the 12-hour clock fix (capture crossed 12 -> 1 o'clock "
        f"or midnight): {stats['clock_fixed']:,} flows in {stats['clock_fixed_apps']:,} apps"
    )
    L.append(f"- **Flows after cleaning: {len(flows):,}**")
    L.append(
        f"- Features kept: {len(feats)} (plus {len(meta)} label/metadata columns)\n"
    )
    L.append("## By class\n")
    L.append("| Class | Apps | Flows | Routine share |\n|---|---|---|---|")
    for k, r in by_class.iterrows():
        L.append(
            f"| {k} | {int(r.apps):,} | {int(r.flows):,} | {r.routine_share:.1%} |"
        )
    L.append("\n## Adware by family\n")
    L.append("| Family | Apps | Flows | Routine share |\n|---|---|---|---|")
    for k, r in by_family.iterrows():
        L.append(
            f"| {k} | {int(r.apps):,} | {int(r.flows):,} | {r.routine_share:.1%} |"
        )
    grp = pd.Series(
        np.where(flows["y"] == 1, "Adware", flows["benign_set"].astype(str)), index=flows.index
    )
    per_app = pd.DataFrame({
        "grp": grp.groupby(flows["app_id"], observed=True).first(),
        "minutes": flows.groupby("app_id", observed=True)["minutes_into_capture"].max(),
    })
    groups = flows.groupby("app_group", observed=True)["app_id"].nunique()
    L.append("\n## Evaluation columns\n")
    L.append(
        f"- `app_group`: {len(groups):,} groups for {flows['app_id'].nunique():,} app IDs; "
        f"{int((groups > 1).sum()):,} groups have more than one app ID "
        f"({int(groups[groups > 1].sum()):,} app IDs)"
    )
    L.append(
        f"- `is_fragment` (≤ {FRAGMENT_MAX_PACKETS} packets): "
        f"{flows['is_fragment'].mean():.1%} of flows"
    )
    L.append(
        f"- Longest capture: {per_app['minutes'].max():.0f} min "
        f"({per_app['minutes'].idxmax()}); captures over 120 min: "
        f"{int((per_app['minutes'] > 120).sum())}"
    )
    L.append(
        f"- `after_reboot` (DHCP request from {UNASSIGNED_IP} at least "
        f"{REBOOT_MIN_MINUTES} min into the capture): {flows['after_reboot'].mean():.1%} of flows"
    )
    per_app["reboot"] = summary.set_index("app_id")["reboot_minute"].reindex(
        per_app.index.astype(str)
    ).to_numpy()
    L.append(
        "\n| Group | Fragment share | Median capture length (min) | Captures with a reboot "
        "| Median reboot minute | Flows after reboot |\n|---|---|---|---|---|---|"
    )
    frag = flows["is_fragment"].groupby(grp).mean()
    after = flows["after_reboot"].groupby(grp).mean()
    by_grp = per_app.groupby("grp")
    capture_minutes = by_grp["minutes"].median()
    rebooted = by_grp["reboot"].agg(lambda s: f"{int(s.notna().sum())} of {len(s)}")
    reboot_minute = by_grp["reboot"].median()
    for g in ["Adware", "Benign2015", "Benign2016", "Benign2017"]:
        L.append(
            f"| {g} | {frag.get(g, float('nan')):.1%} "
            f"| {capture_minutes.get(g, float('nan')):.1f} "
            f"| {rebooted.get(g, '')} | {reboot_minute.get(g, float('nan')):.1f} "
            f"| {after.get(g, float('nan')):.1%} |"
        )
    L.append("\n## Columns removed\n")
    L.append(
        "- Identifying columns: "
        + ", ".join(ID_COLUMNS)
        + " (Timestamp is kept as `timestamp`)"
    )
    L.append(
        "- Duplicate columns (verified on every run; mismatching rows in brackets):"
    )
    for c, n in dup_mismatch.items():
        twin = DUPLICATE_COLUMNS.get(c) or f"{SQUARE_COLUMNS[c]} squared"
        L.append(f"  - {c} = {twin} [{n:,} mismatches]")
    L.append("- Columns that never change: " + ", ".join(constant))
    L.append("\n## Kept as-is\n")
    L.append(
        "Negative values left in place. They should all be -1 'not applicable' "
        "markers; extractor errors are removed or clamped above (see README step 8).\n"
    )
    L.append("| Column | Rows equal to -1 | Rows below -1 | Minimum |\n|---|---|---|---|")
    for c, (n_m1, n_low, lo) in neg_cols.items():
        L.append(f"| {c} | {n_m1:,} | {n_low:,} | {lo:,.0f} |")
    L.append("\n## Features kept\n")
    L.append(", ".join(feats))
    (out_dir / "cleaning_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    if any(dup_mismatch.values()):
        print("WARNING: some 'duplicate' columns did not match; see cleaning_report.md")
    print(
        f"Done in {minutes:.1f} min: {len(flows):,} flows, {len(feats)} features -> {out_dir}"
    )


if __name__ == "__main__":
    main()
