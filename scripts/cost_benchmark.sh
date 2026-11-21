#!/usr/bin/env bash
# Measure training and inference cost on this machine, for the AWS cost estimate: runs step 1 with the
# cache OFF (cached runs report times recorded elsewhere), then prints seconds per update per strategy.
# Usage: scripts/cost_benchmark.sh [placeholder|generous]     (about 3 or 11 minutes)
# Cost per full retrain ~ seconds per update / 3600 x the instance's hourly price.
set -euo pipefail
cd "$(dirname "$0")/.."

labels=${1:-placeholder}
case "$labels" in
    placeholder) config=configs/update_comparison.yaml ;;
    generous)    config=configs/update_comparison_generous_labels.yaml ;;
    *) echo "usage: $0 [placeholder|generous]" >&2; exit 2 ;;
esac

out=${OUTPUT:-results/cost_benchmark_${labels}_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$(dirname "$out")"
python3 -m experiments.update_comparison --config "$config" --output "$out" --cache off > "$out.log"
echo "Full log: $out.log"

python3 - "$out/summary.json" <<'EOF'
import json, os, sys
summary = json.load(open(sys.argv[1]))
print(f'Machine: {os.cpu_count()} logical CPUs')
print('Strategy | updates | training s | s per update | slowest update s | inference s')
for name, s in summary['strategies'].items():
    seconds = [u['seconds'] for u in s['updates'] if u['training_rows']]
    per = sum(seconds) / len(seconds) if seconds else 0.0
    print(f"{name} | {len(seconds)} | {sum(seconds):.1f} | {per:.3f} | {max(seconds, default=0):.3f} | "
          f"{s['timing']['inference_seconds']:.1f}")
print(f"Peak memory {summary['peak_rss_bytes'] / 2**30:.1f} GiB; whole run {summary['runtime_seconds']:.0f} s")
EOF
