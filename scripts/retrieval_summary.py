"""Markdown summary of an AWS retrieval run (scripts/aws_retrieval_bench.sh).

    python3 scripts/retrieval_summary.py results/retrieval/<run>

Tables: the original matrix and the synthetic scaling (median and range over trials, the columns of
docs/developer/flow-retrieval-benchmark.md), the bounded brute-force plans (experiments/brute_memory_benchmark.py,
their own summary.md with exact Linux phase peaks), and the largest reference completed under each memory budget.
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METHODS = ("brute", "bounded", "inverted", "color")
MIB = 2**20


def med(values):
    values = [v for v in values if v is not None]
    if not values:
        return "–", ""
    m = statistics.median(values)
    return m, f" ({min(values):,.3g}-{max(values):,.3g})" if len(values) > 1 else ""


def timing_table(trials, title, key):
    groups = defaultdict(list)
    for t in trials:
        if t.get("outcome", "completed") == "completed":
            groups[(t["reference_rows"], METHODS.index(t["method"]))].append(t)
    print(f"\n### {title}\n")
    print("| Reference rows | Method | Trials | Build ms | Resident bytes | File bytes | Queries/s (range) | "
          "Single-row p50 / p95 ms | 200-row p50 / p95 ms | RSS after build / OS peak MiB |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |")
    for (rows, m), ts in sorted(groups.items()):
        build, _ = med([t["build_seconds"] * 1000 for t in ts])
        qps, qr = med([t["queries_per_second"] for t in ts])
        s50, _ = med([t["single_query_latency_ms"]["p50"] for t in ts])
        s95, _ = med([t["single_query_latency_ms"]["p95"] for t in ts])
        w50, _ = med([t["window_latency_ms"]["p50"] for t in ts])
        w95, _ = med([t["window_latency_ms"]["p95"] for t in ts])
        after, _ = med([t["rss_after_build_bytes"] / MIB for t in ts])
        peak, _ = med([t["os_process_peak_rss_bytes"] / MIB for t in ts])
        print(f"| {rows:,} | {METHODS[m]} | {len(ts)} | {build:,.3f} | {ts[0]['resident_array_bytes']:,} | "
              f"{ts[0]['artifact_bytes']:,} | {qps:,.0f}{qr} | {s50:.3f} / {s95:.3f} | {w50:.2f} / {w95:.2f} | "
              f"{after:.1f} / {peak:.1f} |")


def budget_table(trials):
    print("\n### Fixed memory budgets\n")
    print("| Budget MiB | Method | Largest completed reference | Its OS peak RSS MiB | Its cgroup peak MiB | "
          "Queries/s there | First over budget |")
    print("| ---: | --- | ---: | ---: | ---: | ---: | --- |")
    by = defaultdict(list)
    for t in trials:
        by[(t["budget_mib"], METHODS.index(t["method"]))].append(t)
    for (mib, m), ts in sorted(by.items()):
        done = [t for t in ts if t["outcome"] == "completed"]
        over = [t for t in ts if t["outcome"] != "completed"]
        best = max(done, key=lambda t: t["reference_rows"]) if done else None
        cg = best.get("cgroup_peak_bytes") if best else None
        print(f"| {mib:,} | {METHODS[m]} | {best['reference_rows']:,} | {best['os_process_peak_rss_bytes'] / MIB:.1f} | "
              f"{cg / MIB if cg else float('nan'):.1f} | {best['queries_per_second']:,.0f} | "
              if best else f"| {mib:,} | {METHODS[m]} | none | – | – | – | ", end="")
        print(f"{over[0]['reference_rows']:,} rows ({over[0].get('reason', '')}) |" if over else "none tested |")


def main(root):
    root = Path(root)
    for sub, title in (("subset", "EC2 subset (real reference prefixes, 16,000 archived queries)"),
                       ("original", "Full matrix (real reference prefixes, 16,000 archived queries)"),
                       ("scaled", "Synthetic scaling (copies of the 30,000-row reference)")):
        path = root / sub / "summary.json"
        if path.exists():
            s = json.loads(path.read_text())
            extra = f", {s['queries']:,} queries" if "queries" in s else ""
            timing_table(s["trials"], title + extra, sub)
    for plan in ("main", "diagnose", "batch", "chunks", "scale"):
        path = root / f"memory_{plan}" / "summary.md"
        if path.exists():
            print(f"\n### Bounded brute force, plan `{plan}` (experiments/brute_memory_benchmark.py)\n")
            print(path.read_text().strip())
    path = root / "budget" / "summary.json"
    if path.exists():
        s = json.loads(path.read_text())
        budget_table(s["trials"])
        print(f"\nEnforcement: {s['enforcement']}; {s['queries']} queries per budget trial.")
    path = root / "instance.json"
    if path.exists():
        c = json.loads(path.read_text())
        print(f"\nInstance {c['instance_type']}: {c['uptime_h']:.2f} h, ${c['ec2_usd']:.2f} EC2 + ${c['ebs_usd']:.2f} EBS.")


if __name__ == "__main__":
    main(sys.argv[1])
