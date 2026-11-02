"""
Clean the CIC-AndMal2017 network-flow CSVs (Adware + Benign) for the
CSE 542 Group 15 drift project.

Usage (from this folder):
    python clean_data.py --data-dir "../CIC-AndMal2017" --out-dir output

--data-dir is the folder holding Adware-CSVs.zip and Benign-CSVs.zip.
The CSVs are read straight from the zip files; nothing needs unzipping.

Output (in --out-dir):
    flows_clean.parquet   one row per network flow, cleaned
    per_app_summary.csv   one row per app: rows before/after, routine share, dates
    cleaning_report.md    what was removed and why, with counts

See README.md for a plain-language explanation of every step.
"""

import argparse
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

TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M:%S"  # day/month/year, as in the CSVs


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


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data-dir",
        required=True,
        help="folder with Adware-CSVs.zip and Benign-CSVs.zip",
    )
    ap.add_argument("--out-dir", default="output")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    stats = dict(files=0, raw=0, proto0=0, bad_values=0, neg_duration=0)
    dup_mismatch = {c: 0 for c in list(DUPLICATE_COLUMNS) + list(SQUARE_COLUMNS)}
    app_rows, parts = [], []

    for zname in ["Adware-CSVs.zip", "Benign-CSVs.zip"]:
        with zipfile.ZipFile(data_dir / zname) as zf:
            for member in sorted(zf.namelist()):
                if not member.endswith(".csv"):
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
                df["is_routine"] = routine_mask(df)
                df["timestamp"] = pd.to_datetime(
                    df["Timestamp"], format=TIMESTAMP_FORMAT
                )

                # 4. Drop identifying columns and duplicates; make features numeric.
                df = df.drop(
                    columns=ID_COLUMNS + list(DUPLICATE_COLUMNS) + list(SQUARE_COLUMNS)
                )
                meta = [
                    "app_id",
                    "category",
                    "family",
                    "benign_set",
                    "y",
                    "timestamp",
                    "is_routine",
                ]
                feats = [c for c in df.columns if c not in meta]
                df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")

                # 5. Drop rows with infinite/missing values or a negative duration.
                vals = df[feats].to_numpy(float)
                bad = ~np.isfinite(vals).all(axis=1)
                neg_dur = (df["Flow Duration"] < 0).to_numpy() & ~bad
                stats["bad_values"] += int(bad.sum())
                stats["neg_duration"] += int(neg_dur.sum())
                df = df[~(bad | neg_dur)]

                # 6. Sort each app's flows by time (the CSVs are not in time order).
                df = df.sort_values("timestamp", kind="stable")
                df[feats] = df[feats].astype("float32")
                df["Protocol"] = df["Protocol"].astype("int8")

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
    for c in ["app_id", "category", "family", "benign_set"]:
        flows[c] = flows[c].astype("category")
    flows["y"] = flows["y"].astype("int8")

    # 7. Drop columns that never change anywhere in the data (no information).
    meta = [
        "app_id",
        "category",
        "family",
        "benign_set",
        "y",
        "timestamp",
        "is_routine",
    ]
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
    neg_cols = {c: int((flows[c] < 0).sum()) for c in feats if (flows[c] < 0).any()}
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
    L.append("Negative values left in place (mostly -1 meaning 'not applicable'):\n")
    for c, n in neg_cols.items():
        L.append(f"- {c}: {n:,} rows")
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
