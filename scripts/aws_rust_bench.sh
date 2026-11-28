#!/usr/bin/env bash
# AWS evaluation of the native Rust retrieval backends (A packed partition, B packed histogram, C bitmap,
# D color bitmap), single host and physically distributed over 1/2/4 worker hosts. Runs on the master of a
# native cluster (scripts/aws_spark_cluster.sh up N --script aws_rust_bench.sh); guide: docs/developer/aws-rust.md.
#
# Usage: scripts/aws_rust_bench.sh [--hosts 4] [--populations 30000,60000,120000,240000,480000,960000]
#            [--strong 30000,240000,960000] [--weak 60000,240000] [--latency 30000,960000] [--workers 1,2,4]
#            [--arms A,B,C,D] [--grids tight,broad,grid] [--reps 3] [--skip-native] [--skip-direct]
#            [--skip-distributed] [--spark] [--spark-only] [--compare S3_RUN_URI] [--target-cpu x86-64-v3]
#            [--build-ablation 30000,960000] [--tag NAME]
#
# Reuses the existing harness unchanged: experiments.rust_native_stage / rust_matched_trials / rust_rss_profile
# (single-host four-arm reproduction), scripts/benchmark_rust_distributed.sh prepare / audit / bench / summary
# (physical packages, multiplicity-aware oracle, every output compared with it) and the worker helper
# scripts/aws_rust_distributed_worker.sh. Adds only orchestration: Rust build, input download and checks,
# shard staging to the worker hosts over SSH, one fresh worker per host and epoch, kernel memory high-water
# marks (scripts/proc_hwm.py), incremental S3 sync and the summary (scripts/rust_aws_summary.py).
#
#   1. Single host (this master): native four-arm reproduction at 4K/16K/30K real reference positions;
#      direct (no sockets) A-D at every population (30K real, larger = whole copies of it, synthetic).
#   2. Distributed: coordinator here, workers on separate hosts. Strong scaling: fixed total population, W =
#      1, 2, 4. Weak scaling: fixed population per worker (--weak sizes per worker; W*size total).
#      Batch-1 runs at --latency populations give single-query latency.
#   --target-cpu CPU builds every Rust binary with RUSTFLAGS="-C target-cpu=CPU" (default: none, the portable
#      x86-64 baseline without popcnt); --build-ablation POPS also builds the baseline and runs direct mode at POPS
#      with both binaries, alternating their order per repetition (results under ablation/).
#   3. --spark: the same layouts on a Spark standalone cluster started here (one executor core per worker host,
#      as one Rust worker process per host): experiments/spark_knn.py, map = NumPy class-distance histograms
#      per shard (the repository's oracle function), reduce = sum on the driver. --spark-only skips 1 and 2.
# Environment: RUST_TOOLCHAIN (1.100.0), PRICE (USD per instance hour, 0.0958), REMOTE (ssh; `local` runs the
#   "workers" on this host for a smoke test), WORKER_IPS (comma list instead of the S3 registry), INPUT_PREFIX,
#   WORKLOAD_PREFIX, RUST_INPUTS (package directory, ~/rust-inputs), COMPARE (S3 URI of an earlier Rust run whose
#   records fill the Rust columns of a --spark-only summary).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -r /etc/profile.d/spark.sh ] && source /etc/profile.d/spark.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST

hosts=4; populations=30000,60000,120000,240000,480000,960000; strong=30000,240000,960000; weak=60000,240000
latency=30000,960000; wlist=1,2,4; arms=A,B,C,D; grids=tight,broad,grid; reps=3; tag=rust
native=1; direct=1; distributed=1; spark=0; target_cpu=; ablation=
while [ $# -gt 0 ]; do
    case "$1" in
        --hosts) hosts=$2; shift 2 ;;
        --populations) populations=$2; shift 2 ;;
        --strong) strong=$2; shift 2 ;;
        --weak) weak=$2; shift 2 ;;
        --latency) latency=$2; shift 2 ;;
        --workers) wlist=$2; shift 2 ;;
        --arms) arms=$2; shift 2 ;;
        --grids) grids=$2; shift 2 ;;
        --reps) reps=$2; shift 2 ;;
        --tag) tag=$2; shift 2 ;;
        --skip-native) native=0; shift ;;
        --skip-direct) direct=0; shift ;;
        --skip-distributed) distributed=0; shift ;;
        --spark) spark=1; shift ;;
        --spark-only) spark=1; native=0; direct=0; distributed=0; shift ;;
        --compare) COMPARE=$2; shift 2 ;;
        --target-cpu) target_cpu=$2; shift 2 ;;
        --build-ablation) ablation=$2; shift 2 ;;
        *) sed -n '2,29p' "$0"; exit 2 ;;
    esac
done
words() { echo "${1//,/ }"; }
populations=$(words "$populations"); strong=$(words "$strong"); weak=$(words "$weak"); latency=$(words "$latency")
wlist=$(words "$wlist"); arms=$(words "$arms"); grids=$(words "$grids"); ablation=$(words "$ablation")
case "$target_cpu" in ''|[a-z0-9]*) ;; *) echo "--target-cpu: a CPU name such as x86-64-v3" >&2; exit 2 ;; esac
[ -n "$ablation" ] && [ -z "$target_cpu" ] && { echo "--build-ablation needs --target-cpu" >&2; exit 2; }
[ "$hosts" = 0 ] && distributed=0 && spark=0

BUCKET=${BUCKET:-cse542-g15}
CLUSTER=${SPARK_CLUSTER:-local}
PRICE=${PRICE:-0.0958}
REMOTE=${REMOTE:-ssh}
INPUT_PREFIX=${INPUT_PREFIX:-s3://$BUCKET/inputs/rust-distributed/20261127-c354258-seed542-v1}
INPUT_SHA=a05c3ff3b6acf2194026f927598ad03033652441906ffeffa3b19901dd5da78d
WORKLOAD_PREFIX=${WORKLOAD_PREFIX:-s3://$BUCKET/inputs/retrieval/flow_retrieval_workload_extended_20261125}
py=/opt/venv/bin/python; [ -x "$py" ] || py=$(command -v python3)
export PYTHON=$py
BIN=rust/flow_index/target/release/flow_distributed
NB=rust/flow_index/target/release/native_bench
repo=$PWD

stamp=$(date -u +%Y%m%d_%H%M%S)
root=$repo/results/rust_aws/${tag}_${CLUSTER}_$stamp
dest=s3://$BUCKET/results/rust_aws/$(basename "$root")
inp=${RUST_INPUTS:-$HOME/rust-inputs}       # packages (large) stay outside the synced results
mkdir -p "$root" "$inp"
exec > >(tee -a "$root/run.log") 2>&1
started=$(date -u +%s)

sync_up() {   # raw records and logs; vote arrays (.npy) are verified in place and recorded by SHA-256 only
    [ "$REMOTE" = local ] || ! command -v aws >/dev/null && return 0
    aws s3 sync "$root" "$dest" --only-show-errors --exclude "*.npy" --exclude "*.port" || true
}
cleanup_workers() {
    [ "$distributed" = 1 ] || return 0
    for ((i = 0; i < ${#WIP[@]}; i++)); do on "$i" "pkill -f 'flow_distributed|proc_hwm.py' || true" || true; done
}
finish() {
    local status=$?
    set +e
    [ -n "${syncer:-}" ] && kill "$syncer" 2>/dev/null
    echo "=== Exit status $status"
    cleanup_workers
    "$py" - "$root/cluster.json" "$CLUSTER" "$started" "$(date -u +%s)" "$((1 + ${#WIP[@]}))" "$PRICE" <<'EOF'
import json, sys
path, cluster, start, end, nodes, price = sys.argv[1:]
hours = (int(end) - int(start)) / 3600
json.dump({'cluster': cluster, 'nodes': int(nodes), 'instance_hours_per_node': round(hours, 4),
           'price_per_instance_hour_usd': float(price),
           'ec2_estimate_usd': round(int(nodes) * hours * float(price), 4),
           'ebs_estimate_usd': round(int(nodes) * 30 * 0.08 * hours / 730, 4),
           'note': 'script wall time only; add setup (~10 min per node) for the bill'}, open(path, 'w'), indent=2)
EOF
    if [ -n "${COMPARE:-}" ] && command -v aws >/dev/null; then   # earlier Rust run, for the Spark comparison columns
        aws s3 sync "$COMPARE" "$root/compare" --only-show-errors --exclude "*" --include "*trials.jsonl" --include "*.hwm.json"
        echo "$COMPARE" > "$root/compare/SOURCE"
    fi
    "$py" scripts/rust_aws_summary.py "$root" > "$root/summary.md" 2> "$root/summary.err" && cat "$root/summary.md"
    sync_up && [ "$REMOTE" != local ] && echo "Results: $dest"
    if [ "$REMOTE" != local ] && command -v aws >/dev/null; then
        aws s3 rm "s3://$BUCKET/clusters/$CLUSTER/" --recursive --only-show-errors
    fi
    # Power the worker hosts off now instead of waiting for their 10-minute master watchdog.
    if [ "$REMOTE" = ssh ] && [ -z "${WORKER_IPS:-}" ]; then
        local downs=()
        for ((i = 0; i < ${#WIP[@]}; i++)); do on "$i" "sudo shutdown -h +0" >/dev/null 2>&1 & downs+=($!); done
        for j in "${downs[@]}"; do wait "$j"; done
    fi
}
WIP=()
trap finish EXIT
( while sleep 300; do sync_up; done ) &
syncer=$!

echo "=== Host"
token=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300' || true)
meta() { curl -s -m 2 -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/meta-data/$1" || echo local; }
{
    echo "instance-type $(meta instance-type)"; echo "ami-id $(meta ami-id)"
    echo "availability-zone $(meta placement/availability-zone)"; echo "instance-id $(meta instance-id)"
    uname -a; lscpu; free -b; df -h "$HOME"
} > "$root/host.txt" 2>&1
grep -E "instance-type|Model name|^CPU\(s\)" "$root/host.txt" || true
echo "commit $(git rev-parse HEAD)"; git rev-parse HEAD > "$root/commit.txt"

echo "=== Rust toolchain and build"
if [ -r "$HOME/.cargo/env" ]; then source "$HOME/.cargo/env"; fi
if ! command -v cargo >/dev/null; then
    toolchain=${RUST_TOOLCHAIN:-1.100.0}
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup.sh
    sh /tmp/rustup.sh -y --profile minimal --default-toolchain "$toolchain" -q \
        || { echo "toolchain $toolchain unavailable; using stable"; sh /tmp/rustup.sh -y --profile minimal -q; }
    source "$HOME/.cargo/env"
fi
{ rustc -vV; cargo -V; } | tee "$root/toolchain.txt"
unset RUSTFLAGS
if [ -n "$target_cpu" ]; then export RUSTFLAGS="-C target-cpu=$target_cpu"; fi
echo "RUSTFLAGS=${RUSTFLAGS:-<none: portable x86-64 baseline>}" | tee "$root/build.txt"
# Each flag set builds in its own target directory; the harness's fixed path (rust/flow_index/target/release) only
# ever receives copies, so a swapped binary can never be mistaken by cargo for an up-to-date build.
tdir=$HOME/rust-target-${target_cpu:-baseline}
cargo build --locked --release --quiet --manifest-path rust/flow_index/Cargo.toml --bins --target-dir "$tdir"
mkdir -p "$(dirname "$BIN")"
cp "$tdir/release/flow_distributed" "$tdir/release/native_bench" "$(dirname "$BIN")/"
cp "$tdir/release/flow_distributed" "$HOME/flow_distributed.tuned"
sha256sum "$BIN" "$NB" | tee "$root/binaries.sha256"
if [ -n "$ablation" ]; then   # the portable baseline, for the build-flag ablation only
    env -u RUSTFLAGS cargo build --locked --release --quiet --manifest-path rust/flow_index/Cargo.toml \
        --bin flow_distributed --target-dir "$HOME/rust-target-baseline"
    cp "$HOME/rust-target-baseline/release/flow_distributed" "$HOME/flow_distributed.baseline"
    sha256sum "$HOME/flow_distributed.tuned" "$HOME/flow_distributed.baseline" | tee -a "$root/binaries.sha256"
    if cmp -s "$HOME/flow_distributed.tuned" "$HOME/flow_distributed.baseline"; then
        echo "tuned and baseline binaries are identical: RUSTFLAGS had no effect" >&2; exit 1
    fi
fi

echo "=== Tests"
cargo test --locked --release --quiet --manifest-path rust/flow_index/Cargo.toml --target-dir "$tdir" 2>&1 | grep -E "test result|FAILED|panicked" \
    | tee "$root/rust-tests.txt"
if grep -q FAILED "$root/rust-tests.txt"; then echo "Rust tests failed" >&2; exit 1; fi
"$py" -m unittest tests.test_rust_distributed tests.test_rust_distributed_bench 2>&1 | tail -3 | tee "$root/python-tests.txt"
grep -q '^OK' "$root/python-tests.txt"

echo "=== Inputs"
if [ ! -r "$inp/p30000/package.json" ]; then
    if [ "$REMOTE" = local ]; then
        echo "local mode: put the 30K package in $inp/p30000 and the workload in $inp/upstream" >&2; exit 1
    fi
    mkdir -p "$inp/download" "$inp/p30000" "$inp/upstream"
    aws s3 cp "$INPUT_PREFIX/ARCHIVE.sha256" "$inp/download/" --only-show-errors
    aws s3 cp "$INPUT_PREFIX/inputs.tar.gz" "$inp/download/" --only-show-errors
    ( cd "$inp/download" && sha256sum -c ARCHIVE.sha256 )
    echo "$INPUT_SHA  $inp/download/inputs.tar.gz" | sha256sum -c -
    tar xzf "$inp/download/inputs.tar.gz" -C "$inp/p30000"
    ( cd "$inp/p30000" && sha256sum -c --quiet SHA256SUMS ) && echo "30K package: all files match SHA256SUMS"
    aws s3 cp "$WORKLOAD_PREFIX/" "$inp/upstream/" --recursive --only-show-errors
fi
cp "$inp/p30000/package.json" "$root/package-30000.json"
scripts/benchmark_rust_distributed.sh audit --workload "$inp/upstream" --input "$inp/p30000" | tee "$root/audit-30000.txt"
cells=$inp/p30000/base-cells.npy
for n in $populations; do
    [ "$n" = 30000 ] && continue
    if [ ! -r "$inp/p$n/package.json" ]; then
        rm -rf "$inp/p$n"
        scripts/benchmark_rust_distributed.sh prepare --workload "$inp/upstream" --population "$n" \
            --base-cells "$cells" --cells-sha256 "$(sha256sum "$cells" | cut -d' ' -f1)" --out "$inp/p$n" > /dev/null
    fi
    cp "$inp/p$n/package.json" "$root/package-$n.json"
    scripts/benchmark_rust_distributed.sh audit --workload "$inp/upstream" --input "$inp/p$n" | tee "$root/audit-$n.txt"
done
sync_up

hwm_start() { "$py" scripts/proc_hwm.py --name "$1" --out "$2" & hwm_pid=$!; }
hwm_stop() { kill "$hwm_pid" 2>/dev/null; wait "$hwm_pid" 2>/dev/null || true; }

if [ "$native" = 1 ]; then
    echo "=== Single host: native four-arm reproduction (4K/16K/30K real positions)"
    "$py" -m experiments.rust_native_stage "$inp/upstream" "$root/native/stage" --sizes 4000 16000 30000 --knn-queries 2000 >/dev/null
    "$py" - "$root/native/stage/stage.json" results/rust_eval_stage_20261126_a1/stage.json <<'EOF'
import json, sys
new, old = (json.load(open(p)) for p in sys.argv[1:])
for size in old['sizes']:
    assert new['sizes'][size]['knn_votes_sha256'] == old['sizes'][size]['knn_votes_sha256'], size
print('native stage oracle equals the archived certificate at', ', '.join(old['sizes']))
EOF
    "$py" -m experiments.rust_matched_trials "$NB" "$root/native/stage" "$root/native/direct" --repeats "$reps" | tail -1
    "$py" -m experiments.rust_matched_trials "$NB" "$root/native/stage" "$root/native/wire" --repeats "$reps" --shards 4 | tail -1
    for m in partition histogram bitmap-histogram color-bitmap-histogram; do
        "$py" -m experiments.rust_rss_profile "$NB" "$root/native/stage" "$root/native/profile-$m" --method "$m" \
            --size 30000 --configs 1:5/128:5/1000:5/1:57/128:57/1000:57 | tail -1
    done
    sync_up
fi

if [ "$direct" = 1 ]; then
    echo "=== Single host: direct A-D, populations $populations"
    for n in $populations; do
        out=$root/direct/N$n
        mkdir -p "$root/direct"
        hwm_start flow_distributed "$root/direct/N$n.hwm.json"
        scripts/benchmark_rust_distributed.sh bench --input "$inp/p$n" --out "$out" --arms $arms --workers 0 \
            --grids $grids --reps "$reps" --batch 200 | tail -2
        hwm_stop
        if [[ " $latency " == *" $n "* ]]; then
            hwm_start flow_distributed "$root/direct/N$n-b1.hwm.json"
            scripts/benchmark_rust_distributed.sh bench --input "$inp/p$n" --out "$out-b1" --arms $arms --workers 0 \
                --grids tight grid --reps 1 --batch 1 | tail -1
            hwm_stop
        fi
        sync_up
    done
fi

if [ -n "$ablation" ]; then
    echo "=== Build-flag ablation (direct): baseline vs $target_cpu at $ablation"
    mkdir -p "$root/ablation"
    for ((rep = 0; rep < reps; rep++)); do
        order="baseline tuned"; [ $((rep % 2)) = 1 ] && order="tuned baseline"
        for b in $order; do
            cp "$HOME/flow_distributed.$b" "$BIN"
            for n in $ablation; do
                scripts/benchmark_rust_distributed.sh bench --input "$inp/p$n" --out "$root/ablation/$b-N$n-r$rep" \
                    --arms $arms --workers 0 --grids $grids --reps 1 --batch 200 | tail -1
            done
        done
        sync_up
    done
    cp "$HOME/flow_distributed.tuned" "$BIN"
    sha256sum -c --quiet <(echo "$(sha256sum "$HOME/flow_distributed.tuned" | cut -d' ' -f1)  $BIN")
fi

[ "$distributed" = 1 ] || [ "$spark" = 1 ] || exit 0

echo "=== Worker hosts"
SSHO=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=15
      -o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%h" -o ControlPersist=30m -i "$HOME/.ssh/cluster")
if [ "$REMOTE" = local ]; then
    for ((i = 0; i < hosts; i++)); do WIP+=(127.0.0.1); done
elif [ -n "${WORKER_IPS:-}" ]; then
    read -r -a WIP <<< "${WORKER_IPS//,/ }"
else
    for t in $(seq 1 120); do
        mapfile -t WIP < <(aws s3 ls "s3://$BUCKET/clusters/$CLUSTER/workers/" | awk '{print $4}' | sort -t. -k1,1n -k2,2n -k3,3n -k4,4n)
        [ "${#WIP[@]}" -ge "$hosts" ] && break
        sleep 10
    done
    [ "${#WIP[@]}" -ge "$hosts" ] || { echo "only ${#WIP[@]} of $hosts workers registered" >&2; exit 1; }
    WIP=("${WIP[@]:0:$hosts}")
fi
whome() { if [ "$REMOTE" = local ]; then echo "$HOME/rust-local-hosts/h$1"; else echo /home/ubuntu; fi; }
wrepo() { if [ "$REMOTE" = local ]; then echo "$repo"; else echo /home/ubuntu/cse542-group15; fi; }
on() {   # on I COMMAND: run COMMAND on worker host I
    if [ "$REMOTE" = local ]; then bash -c "$2"; else ssh "${SSHO[@]}" "ubuntu@${WIP[$1]}" "$2"; fi
}
head=$(git rev-parse HEAD); bsum=$(sha256sum "$BIN" | cut -d' ' -f1)
for ((i = 0; i < hosts; i++)); do
    h=$(whome "$i"); r=$(wrepo "$i")
    on "$i" "mkdir -p $h/stage $h/ep"
    if [ "$REMOTE" != local ]; then
        on "$i" "mkdir -p $r/rust/flow_index/target/release"
        scp -q "${SSHO[@]}" "$BIN" "ubuntu@${WIP[$i]}:$r/$BIN"
    fi
    got=$(on "$i" "cd $r && git rev-parse HEAD && sha256sum $BIN | cut -d' ' -f1 && nproc && free -b | awk '/Mem:/{print \$2}'")
    read -r ghead gsum gcpu gmem <<< "$(echo $got)"
    [ "$ghead" = "$head" ] && [ "$gsum" = "$bsum" ] || { echo "worker $i: commit/binary mismatch ($got)" >&2; exit 1; }
    echo "worker $i ${WIP[$i]}: commit ok, binary sha256 ok, $gcpu vCPU, $gmem bytes" | tee -a "$root/workers.txt"
done

# Layouts: strong scaling (fixed N, each W) and weak scaling (fixed N/W).
declare -A seen; layouts=()
add() { local key="$1 $2"; [ -z "${seen[$key]:-}" ] && { seen[$key]=1; layouts+=("$key"); }; return 0; }
for n in $strong; do for w in $wlist; do add "$n" "$w"; done; done
for s in $weak; do for w in $wlist; do add "$((s * w))" "$w"; done; done
echo "layouts (N W): ${layouts[*]}" | tee "$root/layouts.txt"
for key in "${layouts[@]}"; do
    read -r n w <<< "$key"
    [ -r "$inp/p$n/package.json" ] || { echo "population $n not prepared (add it to --populations)" >&2; exit 1; }
done

count=0; failures=0
if [ "$distributed" = 1 ]; then
echo "=== Staging shards to worker hosts"
for key in "${layouts[@]}"; do
    read -r n w <<< "$key"
    for ((i = 0; i < w; i++)); do
        shard=$(printf 'worker-%04d' "$i"); h=$(whome "$i"); d=$h/stage/N$n-w$w
        tar -C "$inp/p$n/w$w" -cf - manifest.txt "$shard" | on "$i" "mkdir -p $d && tar -C $d -xf -"
    done
    echo "staged N=$n W=$w"
done

epoch() {   # epoch N W ARM GRID BATCH OUTDIR: fresh workers on hosts 0..W-1, then one verified bench run
    local n=$1 w=$2 arm=$3 grid=$4 batch=$5 out=$6 i port ep links=() jobs=() ok=1
    count=$((count + 1)); port=$((7400 + count % 200)); ep=$(basename "$out")
    for ((i = 0; i < w; i++)); do
        local h r listen
        h=$(whome "$i"); r=$(wrepo "$i")
        if [ "$REMOTE" = local ]; then listen=127.0.0.1:$((port + 200 * i)); else listen=${WIP[$i]}:$port; fi
        on "$i" "cd $r && scripts/aws_rust_remote_worker.sh $h/stage/N$n-w$w $i $arm $listen $h/ep/$ep.s$i" >/dev/null 2>&1 &
        jobs+=($!); links+=("$listen")
    done
    for ((i = 0; i < w; i++)); do
        on "$i" "timeout 120 bash -c 'until test -s $(whome "$i")/ep/$ep.s$i.port; do sleep 0.1; done'" || ok=0
    done
    if [ "$ok" = 1 ]; then
        hwm_start flow_distributed "$out.coordinator.hwm.json"
        scripts/benchmark_rust_distributed.sh bench --input "$inp/p$n" --out "$out" --arms "$arm" --workers "$w" \
            --endpoints "$(IFS=,; echo "${links[*]}")" --grids "$grid" --batch "$batch" --reps 1 > "$out.bench.log" 2>&1 || ok=0
        hwm_stop
    fi
    [ "$ok" = 1 ] || cleanup_workers
    for j in "${jobs[@]}"; do wait "$j" || ok=0; done
    mkdir -p "$out"
    mv "$out.coordinator.hwm.json" "$out/coordinator.hwm.json" 2>/dev/null
    mv "$out.bench.log" "$out/bench.log" 2>/dev/null
    for ((i = 0; i < w; i++)); do
        local h; h=$(whome "$i")
        on "$i" "cat $h/ep/$ep.s$i.log" > "$out/worker-$i.log" 2>/dev/null
        on "$i" "cat $h/ep/$ep.s$i.hwm.json" > "$out/worker-$i.hwm.json" 2>/dev/null
    done
    if [ "$ok" = 1 ]; then echo "$ep: $(tail -1 "$out/bench.log")"
    else failures=$((failures + 1)); echo "{\"epoch\": \"$ep\"}" >> "$root/failed_epochs.jsonl"; echo "$ep: FAILED"; fi
}

echo "=== Distributed: strong and weak scaling, $reps repetitions"
mkdir -p "$root/dist"
for ((rep = 0; rep < reps; rep++)); do
    for key in "${layouts[@]}"; do
        read -r n w <<< "$key"
        sched=(); for arm in $arms; do for g in $grids; do sched+=("$arm $g"); done; done
        shift_by=$((rep * (${#sched[@]} / 3 + 1) % ${#sched[@]}))
        sched=("${sched[@]:$shift_by}" "${sched[@]:0:$shift_by}")
        for item in "${sched[@]}"; do
            read -r arm g <<< "$item"
            epoch "$n" "$w" "$arm" "$g" 200 "$root/dist/N$n-w$w-$arm-$g-r$rep-b200"
        done
        sync_up
    done
done

echo "=== Distributed: single-query latency (batch 1)"
for n in $latency; do
    for w in $wlist; do
        [ -n "${seen["$n $w"]:-}" ] || continue
        for arm in $arms; do for g in tight grid; do
            epoch "$n" "$w" "$arm" "$g" 1 "$root/dist/N$n-w$w-$arm-$g-r0-b1"
        done; done
        sync_up
    done
done
echo "=== Distributed epochs: $count, failed: $failures"
fi

if [ "$spark" = 1 ]; then
    echo "=== Spark baseline: standalone master on this host, one executor core per worker host"
    if [ "$REMOTE" = local ]; then myip=127.0.0.1; else myip=$(hostname -I | awk '{print $1}'); fi
    sclass=$(dirname "$py")/spark-class; [ -x "$sclass" ] || sclass=$(command -v spark-class)
    shome=$("$py" -c 'import os, pyspark; print(os.path.dirname(pyspark.__file__))')
    if [ "$REMOTE" = local ]; then sstage=$HOME/rust-local-hosts/sstage; else sstage=/home/ubuntu/sstage; fi
    SPARK_HOME=$shome PYSPARK_PYTHON=$py nohup "$sclass" org.apache.spark.deploy.master.Master --host "$myip" \
        --port 7077 --webui-port 8080 > "$root/spark-master.log" 2>&1 < /dev/null &
    smaster=$!
    for t in $(seq 1 60); do timeout 1 bash -c "</dev/tcp/$myip/7077" 2>/dev/null && break; sleep 1; done
    for ((i = 0; i < hosts; i++)); do
        h=$(whome "$i")
        on "$i" "mkdir -p $h/ep; SPARK_HOME=\$($py -c 'import os, pyspark; print(os.path.dirname(pyspark.__file__))') \
            PYSPARK_PYTHON=$py setsid nohup \$(dirname $py)/spark-class org.apache.spark.deploy.worker.Worker \
            spark://$myip:7077 --host ${WIP[$i]} --cores 2 --memory 6g --webui-port 8081 --work-dir $h/spark-work.s$i \
            > $h/ep/spark-worker.s$i.log 2>&1 < /dev/null &"
    done
    for t in $(seq 1 120); do
        [ "$(grep -c 'Registering worker' "$root/spark-master.log")" -ge "$hosts" ] && break; sleep 1
    done
    grep 'Registering worker' "$root/spark-master.log" | tee "$root/spark-workers.txt"
    [ "$(grep -c 'Registering worker' "$root/spark-master.log")" -ge "$hosts" ] || { echo "Spark workers missing" >&2; exit 1; }
    echo "=== Spark: staging each layout to every worker host (executors may run any shard)"
    for key in "${layouts[@]}"; do
        read -r n w <<< "$key"
        for ((i = 0; i < hosts; i++)); do
            tar -C "$inp/p$n/w$w" -cf - . | on "$i" "mkdir -p $sstage/N$n-w$w && tar -C $sstage/N$n-w$w -xf -"
        done
    done
    mkdir -p "$root/spark/hwm"
    sfail=0
    spark_run() {   # spark_run N W BATCH QUERIES LABEL
        local n=$1 w=$2 b=$3 q=$4 label=$5 i h
        for ((i = 0; i < hosts; i++)); do
            h=$(whome "$i")
            on "$i" "pe=\$(basename \$(readlink -f $py)); setsid nohup $py $(wrepo "$i")/scripts/proc_hwm.py --name java \$pe \
                --out $h/ep/$label.s$i.hwm.json > /dev/null 2>&1 < /dev/null & echo \$! > $h/ep/$label.s$i.pid"
        done
        SPARK_HOME=$shome PYSPARK_PYTHON=$py "$py" -m experiments.spark_knn --input "$inp/p$n" --stage "$sstage/N$n-w$w" \
            --workers "$w" --master "spark://$myip:7077" --out "$root/spark" --batch "$b" --queries "$q" \
            --label "$label" --python "$py" --pythonpath "$(wrepo 0)" > "$root/spark/$label.log" 2>&1 \
            || { sfail=$((sfail + 1)); echo "{\"run\": \"$label\"}" >> "$root/failed_epochs.jsonl"; }
        grep -E "verified q/s|Error|rror:" "$root/spark/$label.log" | tail -2
        for ((i = 0; i < hosts; i++)); do
            h=$(whome "$i")
            on "$i" "kill \$(cat $h/ep/$label.s$i.pid) 2>/dev/null; sleep 0.3; cat $h/ep/$label.s$i.hwm.json" \
                > "$root/spark/hwm/$label.s$i.json" 2>/dev/null
        done
    }
    for ((rep = 0; rep < reps; rep++)); do
        for key in "${layouts[@]}"; do
            read -r n w <<< "$key"
            spark_run "$n" "$w" 200 2000 "spark-N$n-w$w-grid-r$rep-b200"
        done
        sync_up
    done
    echo "=== Spark: single-query latency (batch 1, first 200 queries)"
    for n in $latency; do
        for w in $wlist; do
            [ -n "${seen["$n $w"]:-}" ] || continue
            spark_run "$n" "$w" 1 200 "spark-N$n-w$w-grid-r0-b1"
        done
    done
    kill "$smaster" 2>/dev/null
    for ((i = 0; i < hosts; i++)); do on "$i" "pkill -f deploy.worker.Worker || true" || true; done
    echo "=== Spark runs failed: $sfail"
    failures=$((failures + sfail))
fi
[ "$failures" = 0 ]
