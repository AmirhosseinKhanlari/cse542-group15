"""Write the partitioned PSI benchmark inputs: the reference bins and ×K copies of the flows.

    python3 spark/prepare_psi_data.py --source data-cleaning/output/flows_sorted.parquet \
        --dest s3://cse542-g15/data/psi --scales 1 10

Writes, under --dest:
  reference.json         the drift detector's frozen v3 reference (--reference, SHA-256 checked), copied
                         byte for byte; or, with --fit-reference, drift_psi.fit_reference on the training apps
  x<K>/part-NNNNN.parquet  feature columns plus row_id, --rows-per-file rows each; x<K> holds K copies of
                         the flows in their sorted order, copy c with row_id offset c * rows
  manifest.json          what was written, with the source's SHA-256 and the app-group file used

Rows of final_test and excluded apps are left out (final_test is reserved; see docs/data/app-groups.md).
Copies are for systems benchmarking only, never more independent malware samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drift_detection"))
sys.path.insert(0, str(ROOT / "spark"))
import drift_psi  # noqa: E402
from psi_spark import _fs_and_path, read_text  # noqa: E402

SKIPPED_GROUPS = ("final_test", "excluded")
# The frozen v3 detector reference (36,000 benign + 4,000 adware training flows), as pinned by
# experiments/bounded_replay.py; its thresholds sit next to it.
FROZEN_REFERENCE = "results/mixed_replay_20261120_v3_clean/reference.json"
FROZEN_REFERENCE_SHA256 = "374ccca5ddbd94a9e08cc6133d68745fc279eb38d06ea038f3e8bad6d1452cf6"


def sha256(uri: str) -> str:
    fs, path = _fs_and_path(uri)
    h = hashlib.sha256()
    with fs.open_input_stream(path) as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bytes(uri: str, data: bytes) -> None:
    fs, path = _fs_and_path(uri)
    if not uri.startswith("s3://"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    with fs.open_output_stream(path) as fh:
        fh.write(data)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="data-cleaning/output/flows_sorted.parquet")
    p.add_argument("--app-groups", default="splits/app_groups_v3.json")
    p.add_argument("--dest", required=True, help="local directory or s3://bucket/prefix")
    p.add_argument("--scales", type=int, nargs="+", default=[1])
    p.add_argument("--reference", default=FROZEN_REFERENCE, help="detector reference.json (local or s3://)")
    p.add_argument("--reference-sha256", default=FROZEN_REFERENCE_SHA256,
                   help="expected SHA-256 of --reference; empty to skip the check")
    p.add_argument("--fit-reference", action="store_true",
                   help="fit a new reference on the training apps instead of using --reference")
    p.add_argument("--rows-per-file", type=int, default=100_000)
    p.add_argument("--limit-rows", type=int, help="keep only the first N rows (tests)")
    args = p.parse_args(argv)
    dest = args.dest.rstrip("/")

    fs, path = _fs_and_path(args.source)
    table = pq.read_table(path, filesystem=fs)
    groups = json.loads(Path(args.app_groups).read_text())["groups"]
    skip = pa.array(sorted({a for g in SKIPPED_GROUPS for a in groups.get(g, [])}))
    keep = pc.invert(pc.is_in(pc.cast(table["app_id"], pa.string()), value_set=skip))
    table = table.filter(keep)
    if args.limit_rows:
        table = table.slice(0, args.limit_rows)

    if args.fit_reference:   # features and reference exactly as the drift detector builds them
        head = table.slice(0, 1000).to_pandas()
        features = drift_psi.select_features(head)
        training = pa.array(groups["training"])
        is_train = pc.is_in(pc.cast(table["app_id"], pa.string()), value_set=training)
        train_df = table.filter(is_train).select(features).to_pandas()
        ref_bytes = json.dumps(drift_psi.fit_reference(train_df, features)).encode()
        ref_source, ref_sha = "fit_reference(training apps)", hashlib.sha256(ref_bytes).hexdigest()
    else:
        fs_ref, ref_path = _fs_and_path(args.reference)
        with fs_ref.open_input_stream(ref_path) as fh:
            ref_bytes = fh.read()
        ref_source, ref_sha = args.reference, hashlib.sha256(ref_bytes).hexdigest()
        if args.reference_sha256 and ref_sha != args.reference_sha256:
            sys.exit(f"{args.reference}: SHA-256 {ref_sha} is not the expected {args.reference_sha256}")
    ref = json.loads(ref_bytes)
    missing = [f for f in ref if f not in table.column_names]
    if missing:
        sys.exit(f"reference features missing from {args.source}: {missing}")
    previous = {}
    try:
        previous = json.loads(read_text(f"{dest}/manifest.json"))
    except (FileNotFoundError, OSError):
        pass
    if previous and previous.get("reference_sha256") != ref_sha:
        sys.exit(f"{dest} was prepared with another reference ({previous.get('reference_sha256')}): "
                 "use a new --dest")
    write_bytes(f"{dest}/reference.json", ref_bytes)

    data = table.select(list(ref))                    # constant features are not in the reference
    rows = data.num_rows
    if previous and previous.get("rows_per_copy") != rows:
        sys.exit(f"{dest} holds copies of {previous.get('rows_per_copy')} rows, not {rows}: use a new --dest")
    written = dict(previous.get("scales", {}))
    for k in args.scales:
        n_files = 0
        for c in range(k):
            for start in range(0, rows, args.rows_per_file):
                chunk = data.slice(start, args.rows_per_file)
                row_id = pa.array(np.arange(start, start + chunk.num_rows, dtype=np.int64) + c * rows)
                chunk = chunk.append_column("row_id", row_id)
                fs_out, out = _fs_and_path(f"{dest}/x{k}/part-{n_files:05d}.parquet")
                if not args.dest.startswith("s3://"):
                    Path(out).parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(chunk, out, filesystem=fs_out, compression="snappy")
                n_files += 1
        written[f"x{k}"] = {"rows": rows * k, "files": n_files}
        print(f"x{k}: {rows * k:,} rows in {n_files} files")

    manifest = {"source": args.source, "source_sha256": sha256(args.source), "app_groups": args.app_groups,
                "reference": ref_source, "reference_sha256": ref_sha,
                "skipped_groups": list(SKIPPED_GROUPS), "rows_per_copy": rows, "features": list(ref),
                "rows_per_file": args.rows_per_file, "scales": written}
    write_bytes(f"{dest}/manifest.json", json.dumps(manifest, indent=2).encode())
    print(f"{len(ref)} features; reference and manifest in {dest}")


if __name__ == "__main__":
    main()
