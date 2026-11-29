"""Linux-only validation of the systemd limits backend and cgroup counters (run as root on Ubuntu 24.04 / EC2).

    sudo python3 tests/linux/systemd_limits_check.py OUT_DIR

Known-allocation, busy/idle CPU, CPU throttling, OOM (OOMPolicy=continue: the allocating child dies, the
wrapper survives and records oom_kill) and runtime limits. Prints one JSON line per check and exits non-zero on
any failure. Needs no third-party packages.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scheduler import limits  # noqa: E402

ALLOC = ('import time\nb=bytearray({mib}*2**20)\nfor i in range(0,len(b),4096): b[i]=1\ntime.sleep(1)\n')
CHILD_OOM = ('import subprocess,sys\nr=subprocess.run([sys.executable,"-c","b=bytearray(600*2**20)\\n'
             'for i in range(0,len(b),4096): b[i]=1"])\nprint("child", r.returncode)\n')

# A phase under its own MemoryMax (64 MiB) inside a 512 MiB job slice allocates 160 MiB: the scope's cap kills it;
# the job survives and reports the phase's exit status (what scalability.py records for an OOM arm).
CAPPED_PHASE = ('import os,subprocess,sys\nr=subprocess.run(["systemd-run","--scope","--quiet","--collect",'
                '"--slice="+os.environ["CSE542_RUNNER_SLICE"],"-p","MemoryMax=64M","-p","MemorySwapMax=0",'
                'sys.executable,"-c","b=bytearray(160*2**20)\\nfor i in range(0,len(b),4096): b[i]=1"])\n'
                'print("phase", r.returncode)\n')


def run(out, name, code, **lim):
    return limits.run_limited([sys.executable, '-c', code], backend='systemd', unit=f'cse542-check-{name}',
                              cwd=str(ROOT), env={'PYTHONPATH': str(ROOT), 'PATH': '/usr/bin:/bin'},
                              log_path=str(out / f'{name}.log'), sidecar_path=str(out / f'{name}.json'),
                              limits={'memory_mib': 512, 'cpus': 1, 'runtime_seconds': 30, **lim},
                              python=sys.executable)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, ok, **facts):
        checks.append(ok)
        print(json.dumps({'check': name, 'ok': bool(ok), **facts}, default=str), flush=True)

    r = run(out, 'alloc200', ALLOC.format(mib=200))
    peak = r['peak_memory_bytes']
    check('known allocation 200 MiB: exact cgroup peak', r['termination'] == 'exited' and
          200 * 2**20 <= peak <= 260 * 2**20, peak_mib=peak / 2**20, source=r['peak_memory_source'],
          anon_end=r['memory'].get('anon_bytes_at_end'))
    busy = run(out, 'busy', 'import time\nt=time.time()\nwhile time.time()-t<2: pass')
    idle = run(out, 'idle', 'import time; time.sleep(2)')
    check('busy loop ~2 s CPU, idle ~0', busy['cpu_seconds'] > 1.7 and idle['cpu_seconds'] < 0.3,
          busy_cpu=busy['cpu_seconds'], idle_cpu=idle['cpu_seconds'], user_usec=busy['cpu'].get('user_usec'))
    thr = run(out, 'throttle', 'import time\nt=time.time()\nwhile time.time()-t<2: pass', cpus=0.25)
    check('CPUQuota 25% throttles a busy loop', thr['cpu'].get('nr_throttled', 0) > 0 and
          thr['cpu'].get('throttled_usec', 0) > 500000 and thr['cpu_seconds'] < 1.0,
          throttled_usec=thr['cpu'].get('throttled_usec'), nr_throttled=thr['cpu'].get('nr_throttled'),
          cpu=thr['cpu_seconds'])
    oom = run(out, 'oom', CHILD_OOM, memory_mib=256)
    check('OOM of a child is recorded; the job is classified oom; wrapper survives',
          oom['termination'] == 'oom' and oom['oom_kills'] >= 1 and oom['sampler_final'],
          oom_kills=oom['oom_kills'], events=oom['memory_events'], exit_code=oom['exit_code'],
          peak_mib=(oom['peak_memory_bytes'] or 0) / 2**20)
    slow = run(out, 'timeout', 'import time; time.sleep(60)', runtime_seconds=2)
    check('RuntimeMaxSec gives timeout', slow['termination'] == 'timeout' and slow['wall_seconds'] < 40,
          wall=slow['wall_seconds'], result=slow['systemd'].get('result'))
    io = run(out, 'io', 'import os\nf=open("/var/tmp/cse542-io-check","wb")\nf.write(os.urandom(64*2**20))\n'
                        'f.flush(); os.fsync(f.fileno()); f.close(); os.remove("/var/tmp/cse542-io-check")')
    check('cgroup io.stat sees fsync-ed writes', (io['io'] or {}).get('wbytes', 0) >= 60 * 2**20,
          wbytes=(io['io'] or {}).get('wbytes'), host_steal=(io['host'] or {}).get('steal_seconds'))
    scope = ('import os,subprocess,sys\nsubprocess.run(["systemd-run","--scope","--quiet","--collect",'
             '"--slice="+os.environ["CSE542_RUNNER_SLICE"],sys.executable,"-c",'
             '"import time\\nb=bytearray({mib}*2**20)\\nfor i in range(0,len(b),4096): b[i]=1\\ntime.sleep(1)"])\n')
    nested = run(out, 'nested', scope.format(mib=300), memory_mib=1024)
    check('memory of a nested systemd-run --scope phase counts in the job peak (slice)',
          nested['termination'] == 'exited' and nested['peak_memory_bytes'] >= 300 * 2**20,
          peak_mib=nested['peak_memory_bytes'] / 2**20, slice=nested.get('slice'))
    nested_oom = run(out, 'nestedoom', scope.format(mib=600), memory_mib=256)
    check('OOM inside a nested scope is classified oom', nested_oom['termination'] == 'oom',
          oom_kills=nested_oom['oom_kills'], events=nested_oom['memory_events'])
    capped = run(out, 'nestedcap', CAPPED_PHASE, memory_mib=512)
    check('a nested phase killed by its own lower cap (retrieval R3) is a recorded outcome, not a job oom',
          capped['termination'] == 'exited' and capped['exit_code'] == 0 and capped['nested_oom_kills'] >= 1
          and capped['oom_kills'] == 0, nested_oom_kills=capped['nested_oom_kills'],
          events=capped['memory_events'], events_local=capped['memory_events_local'])
    escape = ('import os,subprocess\nsubprocess.Popen(["systemd-run","--scope","--quiet","--slice="+'
              'os.environ["CSE542_RUNNER_SLICE"],"sleep","600"],start_new_session=True,'
              'stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\nimport time; time.sleep(1)\n')
    left = run(out, 'escape', escape)
    alive = [pid for pid in left.get('leftover_pids_killed_at_end') or [] if Path(f'/proc/{pid}').exists()]
    check('a daemon the job left behind in its slice is killed at the end',
          bool(left.get('leftover_pids_killed_at_end')) and not alive,
          leftover=left.get('leftover_pids_killed_at_end'), still_alive=alive)
    return 0 if all(checks) else 1


if __name__ == '__main__':
    sys.exit(main())
