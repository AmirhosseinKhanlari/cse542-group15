"""Summarize psi_bench.py results (JSON lines) as a Markdown table.

    python3 spark/psi_summary.py results/spark/<run>/results.jsonl [results/spark/<run>/cluster.json]

Per scale, worker count and variant: number of runs, median / min / max wall time of the warm repeats
(repeat 0 is reported separately as the cold run), rows/s, shuffle written, peak executor memory, cost of
the median run, speedup over one worker, and whether every run matched the sequential counts exactly.
"Cost $" prices the median run on a cluster of exactly its size (workers + master); cluster.json, when
given, adds the actual bill of the whole cluster, idle nodes and setup time included.
"""
import json
import statistics
import sys
from collections import defaultdict


def mib(x):
    return f"{x / 2**20:.1f}" if x else "–"


def per_node(runs):
    """Peak memory of every executor (one per worker node) in each application, in MiB."""
    apps = defaultdict(dict)
    for r in runs:
        for e in r.get("executor_peaks", []):
            key, node = (r["scale"], r["workers"]), f"{e['host']} (executor {e['executor']})"
            old = apps[key].get(node, (0, 0, 0))
            apps[key][node] = (max(old[0], e["python_rss_bytes"]), max(old[1], e["jvm_rss_bytes"]),
                               max(old[2], e["jvm_heap_bytes"]))
    if not apps:
        return
    print("\nPer-node peak memory in each application (MiB; Python worker RSS / executor JVM RSS / JVM heap):\n")
    print("| Scale | Workers | Per node |")
    print("| --- | --- | --- |")
    for (scale, workers), hosts in sorted(apps.items()):
        cells = "; ".join(f"{h}: {mib(p)} / {mib(r)} / {mib(j)}" for h, (p, r, j) in sorted(hosts.items()))
        print(f"| x{scale} | {workers} | {cells} |")


def main(path, cluster=None):
    lines = [json.loads(line) for line in open(path) if line.strip()]
    runs = [r for r in lines if not r.get("skipped")]
    skipped = sorted({(r["scale"], r["workers"], r["variant"], r["skipped"]) for r in lines if r.get("skipped")})
    groups = defaultdict(list)
    for r in runs:
        where = f"{r['workers']} workers" if r["workers"] else "local"
        if r.get("psi_on", "driver") == "reducers":
            where += ", PSI on reducers"
        groups[(r["scale"], where, r["variant"])].append(r)

    def warm(rs):
        w = [r["wall_s"] for r in rs if r["repeat"] > 0]
        return w or [r["wall_s"] for r in rs]

    base = {(s, v, where.partition(",")[2]): statistics.median(warm(rs))
            for (s, where, v), rs in groups.items() if where.startswith("1 workers")}
    seq = {}                                   # S's median per scale (S runs once per scale and mode)
    for (s, where, v), rs in groups.items():
        if v == "S":
            seq.setdefault(s, statistics.median(warm(rs)))
    print("| Scale | Rows | Where | Variant | Runs | Cold s | Warm median s (min-max) | Rows/s | "
          "Shuffle MiB | Peak exec Python RSS MiB | Peak exec JVM heap MiB | Cost $ | Speedup vs 1 | Speedup vs S | "
          "Equal to S |")
    print("|" + " --- |" * 15)
    for (scale, where, variant), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        w = warm(rs)
        med = statistics.median(w)
        cold = next((r["wall_s"] for r in rs if r["repeat"] == 0), None)
        rows = rs[0]["rows"]
        shuffle = statistics.median([r.get("shuffle_write_bytes", 0) for r in rs])
        py = max(r.get("peak_executor_python_rss_bytes", 0) for r in rs)
        jvm = max(r.get("peak_executor_jvm_heap_bytes", 0) for r in rs)
        nodes = 1 if variant == "S" else rs[0]["nodes_billed"]   # S needs one machine, not a cluster
        cost = nodes * rs[0]["price_per_hour"] * med / 3600
        b = base.get((scale, variant, where.partition(",")[2]))
        speedup = f"{b / med:.2f}" if b and variant != "S" else "–"
        vs_s = f"{seq[scale] / med:.2f}" if scale in seq and variant != "S" else "–"
        ok = all(r["counts_equal_S"] and r["psi_equal_S"] for r in rs)
        print(f"| x{scale} | {rows:,} | {where} | {variant} | {len(rs)} | {cold:.2f} | {med:.2f} ({min(w):.2f}-{max(w):.2f}) "
              f"| {rows / med:,.0f} | {mib(shuffle)} | {mib(py)} | {mib(jvm)} | {cost:.5f} | {speedup} | {vs_s} | {'yes' if ok else 'NO'} |")
    per_node(runs)
    print("\nCost $ = (workers + 1 master) x price x median wall time; S, which runs on the driver alone, is "
          "priced as one machine. Memory peaks are per application, sampled every 0.5 s.")
    if skipped:
        print("\nSkipped: " + "; ".join(f"{v} at x{k} with {w or 'local'} workers ({why})" for k, w, v, why in skipped))
    if cluster:
        c = json.load(open(cluster))
        print(f"\nWhole cluster {c['cluster']}: {c['nodes']} x {c['instance_type']} at ${c['price_per_hour']}/h for "
              f"{c['master_uptime_h']:.2f} h = ${c['ec2_usd']:.2f} EC2 + ${c['ebs_usd']:.2f} EBS (estimate).")


if __name__ == "__main__":
    main(*sys.argv[1:3])
