"""Markdown summary of a distributed-PSI run on the development workload (scripts/aws_psi_dev_bench.sh).

    python3 spark/psi_dev_summary.py results/psi_dev/<run>/results.jsonl [results/psi_dev/<run>/cluster.json]

Per mode, worker count, replica factor and phase: runs, median wall time (range), flows/s, windows/s, window
latency p50/p95, speedup over the sequential reference and over one worker (with speedup / workers), cost per
run and per million flows, payload and read bytes, correctness (sequential and trace). Then per-node memory.
"""
import json
import statistics
import sys
from collections import defaultdict

MIB = 2**20


def main(path, cluster=None):
    runs = [json.loads(line) for line in open(path) if line.strip()]
    groups = defaultdict(list)
    for r in runs:
        scheme = f"{r.get('windows_per_job', 1)}w/{r.get('shards_per_task', 1)}s" if r["mode"] != "sequential" else ""
        groups[(r["replicas"], r["phase"], scheme, r["mode"] != "sequential", r["workers"])].append(r)
    med = {k: statistics.median(x["wall_s"] for x in v) for k, v in groups.items()}
    print("| Replicas | Phase | Mode (windows per job / shards per task) | Workers | Runs | Wall s median (range) | Flows/s | Windows/s | "
          "Window p50 / p95 ms | vs sequential | vs 1 worker (per worker) | $ per run | $ per M flows | "
          "Result payload KiB | Read KiB | Equal to sequential | Trace alarms / PSI exact |")
    print("|" + " --- |" * 17)
    for key in sorted(groups):
        rs = groups[key]
        replicas, phase, scheme, distributed, workers = key
        m = med[key]
        walls = [x["wall_s"] for x in rs]
        seq = med.get((replicas, phase, "", False, 0))
        one = med.get((replicas, phase, scheme, True, 1))
        vs_seq = f"{seq / m:.2f}" if seq and distributed else "–"
        vs_one = f"{one / m:.2f} ({one / m / workers:.2f})" if one and distributed else "–"
        r0 = rs[0]
        p50 = statistics.median(x["window_latency_p50_ms"] for x in rs)
        p95 = statistics.median(x["window_latency_p95_ms"] for x in rs)
        cost = statistics.median(x["cost_usd"] for x in rs)
        cpm = statistics.median(x["cost_per_million_flows_usd"] for x in rs)
        eq = all(x["equal_sequential"] in (True, None) for x in rs)
        tr = [x.get("trace") or {} for x in rs]
        trace = (f"{'yes' if all(t.get('alarms_equal') for t in tr) else 'NO'} / "
                 f"{'yes' if all(t.get('psi_exact') for t in tr) else 'max diff %.1e' % max(t.get('psi_max_abs_diff', 0) for t in tr)}"
                 if all(tr) else "–")
        print(f"| x{replicas} | {phase} | {'spark ' + scheme if distributed else 'sequential'} | {workers or '–'} | {len(rs)} | "
              f"{m:.3f} ({min(walls):.3f}-{max(walls):.3f}) | {r0['rows'] / m:,.0f} | {r0['windows'] / m:,.1f} | "
              f"{p50:.1f} / {p95:.1f} | {vs_seq} | {vs_one} | {cost:.6f} | {cpm:.4f} | "
              f"{statistics.median(x['result_payload_bytes'] for x in rs) / 1024:,.0f} | "
              f"{statistics.median(x['bytes_read'] for x in rs) / 1024:,.0f} | {'yes' if eq else 'NO'} | {trace} |")
    cold = [r for r in runs if r.get("cold_end_to_end_s") is not None]
    if cold:
        print("\nCold end to end (Spark session start + executor registration + first run from S3): " +
              "; ".join(f"x{r['replicas']} {r['windows_per_job']}w/{r['shards_per_task']}s w{r['workers']}: "
                        f"{r['cold_end_to_end_s']:.1f} s" for r in cold))
    nodes = defaultdict(dict)
    for r in runs:
        for e in r.get("executor_peaks", []):
            k = (r["workers"], r["replicas"])
            old = nodes[k].get(e["host"], (0, 0))
            nodes[k][e["host"]] = (max(old[0], e["python_rss_bytes"]), max(old[1], e["jvm_rss_bytes"]))
    if nodes:
        print("\nPer-node peak memory (MiB, Python workers / executor JVM RSS), per application and replica factor:\n")
        print("| Workers | Replicas | Per node |\n| --- | --- | --- |")
        for (w, rep), hosts in sorted(nodes.items()):
            print(f"| {w} | x{rep} | " + "; ".join(f"{h}: {p / MIB:.0f} / {j / MIB:.0f}" for h, (p, j) in sorted(hosts.items())) + " |")
    drv = max(r["driver_peak_rss_bytes"] for r in runs) / MIB
    print(f"\nCoordinator (driver) peak RSS: {drv:.0f} MiB. Jobs in flight: "
          f"{sorted({r.get('in_flight_jobs') for r in runs if r['mode'] == 'spark'})}; cores per worker host: "
          f"{sorted({r['cores_per_worker'] for r in runs if r['mode'] == 'spark'})}; numeric threads 1.")
    if cluster:
        c = json.load(open(cluster))
        print(f"\nWhole cluster {c['cluster']}: {c['nodes']} x {c['instance_type']} for {c['master_uptime_h']:.2f} h = "
              f"${c['ec2_usd']:.2f} EC2 + ${c['ebs_usd']:.2f} EBS (estimate).")


if __name__ == "__main__":
    main(*sys.argv[1:3])
