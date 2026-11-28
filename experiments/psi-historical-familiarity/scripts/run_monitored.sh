#!/bin/sh
# Run one pilot stage under `nice -n 10` and `/usr/bin/time -l` (macOS) with host-resource monitoring.
#
#     run_monitored.sh STAGE_NAME MONITOR_DIR command [args...]
#
# Writes MONITOR_DIR/STAGE_NAME.{before,after}.txt (swap, memory-free %, vm_stat swap/page counters, load,
# disk), MONITOR_DIR/STAGE_NAME.samples.tsv (every 5 s: time, swap used, memory-free %, summed RSS and CPU of
# this experiment's python/mantis_bench processes, the largest single such process) and
# MONITOR_DIR/STAGE_NAME.time.txt (the stage's /usr/bin/time -l output, stdout/stderr in STAGE_NAME.log).
# Measurement only: it never changes priorities of other processes, Docker or Colima.
set -u
name=$1; dir=$2; shift 2
mkdir -p "$dir"
snap() {
  {
    date '+time %Y-%m-%dT%H:%M:%S%z'
    printf 'swapusage %s\n' "$(sysctl -n vm.swapusage)"
    memory_pressure 2>/dev/null | grep 'free percentage' | sed 's/^/memory_pressure /'
    vm_stat | grep -E 'Swapins|Swapouts|Pageouts|Pages free|occupied by compressor' | sed 's/^/vm_stat /'
    printf 'loadavg %s\n' "$(sysctl -n vm.loadavg)"
    df -k "$HOME/data" | tail -1 | awk '{print "disk_avail_kb " $4}'
  } > "$1"
}
snap "$dir/$name.before.txt"
(
  printf 'time\tswap_used\tmem_free_pct\texp_rss_kb\texp_cpu_pct\tmax_proc_rss_kb\tmax_proc\n'
  while :; do
    s=$(sysctl -n vm.swapusage | awk '{print $6}')
    m=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/ {print $2}')
    p=$(ps -Ao rss=,%cpu=,command= | grep -E 'run_pilot\.py|release/mantis_bench' | grep -v grep \
        | awk '{r+=$1; c+=$2; if ($1>mx) {mx=$1; n=$3" "$4}} END {printf "%d\t%.1f\t%d\t%s", r, c, mx, n}')
    printf '%s\t%s\t%s\t%s\n' "$(date '+%H:%M:%S')" "$s" "$m" "$p"
    sleep 5
  done
) > "$dir/$name.samples.tsv" 2>/dev/null &
sampler=$!
/usr/bin/time -l nice -n 10 "$@" > "$dir/$name.log" 2> "$dir/$name.time.txt"
rc=$?
kill "$sampler" 2>/dev/null
snap "$dir/$name.after.txt"
echo "exit $rc" >> "$dir/$name.after.txt"
exit $rc
