"""Instance, CPU topology and software provenance for scheduler records (no pipeline imports)."""
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from scheduler import protocol as p

IMDS = 'http://169.254.169.254/latest'
CPU_FLAGS = ('popcnt', 'avx', 'avx2', 'avx512f', 'bmi2', 'sse4_2')


def ec2_identity(timeout=1.0):
    """IMDSv2 instance identity, or None outside EC2."""
    try:
        token = urllib.request.urlopen(urllib.request.Request(
            f'{IMDS}/api/token', method='PUT', headers={'X-aws-ec2-metadata-token-ttl-seconds': '300'}),
            timeout=timeout).read().decode()
        doc = urllib.request.urlopen(urllib.request.Request(
            f'{IMDS}/dynamic/instance-identity/document', headers={'X-aws-ec2-metadata-token': token}),
            timeout=timeout).read()
        ident = json.loads(doc)
        out = {k: ident.get(k) for k in ('instanceId', 'instanceType', 'availabilityZone', 'region', 'imageId',
                                         'architecture', 'pendingTime', 'privateIp')}
        for name, path in (('lifecycle', 'meta-data/instance-life-cycle'), ('placement_group',
                                                                             'meta-data/placement/group-name')):
            try:
                out[name] = urllib.request.urlopen(urllib.request.Request(
                    f'{IMDS}/{path}', headers={'X-aws-ec2-metadata-token': token}), timeout=timeout).read().decode()
            except Exception:               # noqa: BLE001 - optional metadata
                out[name] = None
        return out
    except Exception:                       # noqa: BLE001 - any failure means "not on EC2"
        return None


def cpu_topology():
    out = {'logical_cpus': os.cpu_count(), 'machine': platform.machine()}
    if hasattr(os, 'sched_getaffinity'):
        out['affinity'] = sorted(os.sched_getaffinity(0))
    if sys.platform.startswith('linux'):
        try:
            text = Path('/proc/cpuinfo').read_text()
            model = next((line.split(':', 1)[1].strip() for line in text.splitlines()
                          if line.startswith('model name')), None)
            flags = next((line.split(':', 1)[1].split() for line in text.splitlines() if line.startswith('flags')), [])
            out.update(model=model, flags={flag: flag in flags for flag in CPU_FLAGS})
        except OSError:
            pass
        if shutil.which('lscpu'):
            try:
                data = json.loads(subprocess.run(['lscpu', '-J'], capture_output=True, text=True, timeout=10).stdout)
                fields = {e['field'].rstrip(':'): e['data'] for e in data.get('lscpu', [])}
                out['lscpu'] = {k: fields.get(k) for k in ('Architecture', 'CPU(s)', 'Thread(s) per core',
                                                           'Core(s) per socket', 'Socket(s)', 'NUMA node(s)',
                                                           'Model name', 'L1d cache', 'L2 cache', 'L3 cache',
                                                           'Hypervisor vendor')}
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        try:
            out['memory_total_bytes'] = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text()
                                                 .splitlines() if line.startswith('MemTotal'))) * 1024
        except (OSError, StopIteration, ValueError):
            pass
    elif sys.platform == 'darwin':
        def sysctl(name):
            return subprocess.run(['sysctl', '-n', name], capture_output=True, text=True).stdout.strip()
        out.update(model=sysctl('machdep.cpu.brand_string'), memory_total_bytes=int(sysctl('hw.memsize') or 0))
    return out


def os_release():
    try:
        fields = dict(line.split('=', 1) for line in Path('/etc/os-release').read_text().splitlines() if '=' in line)
        return fields.get('PRETTY_NAME', '').strip('"')
    except OSError:
        return platform.platform()


def software(python):
    """Interpreter and installed packages of the job interpreter (pip freeze, hashed and listed)."""
    out = {'scheduler_python': sys.version.split()[0], 'job_python': python, 'kernel': platform.release(),
           'os': os_release(), 'systemd': None}
    try:
        res = subprocess.run([python, '-c', 'import sys; print(sys.version.split()[0])'], capture_output=True,
                             text=True, timeout=60)
        out['job_python_version'] = res.stdout.strip()
        freeze = subprocess.run([python, '-m', 'pip', 'freeze', '--all'], capture_output=True, text=True,
                                timeout=120).stdout
        packages = sorted(line for line in freeze.splitlines() if line.strip())
        out['packages'] = packages
        out['packages_sha256'] = p.sha256_bytes('\n'.join(packages).encode())
    except (OSError, subprocess.SubprocessError):
        out['packages'] = None
    if shutil.which('systemctl'):
        res = subprocess.run(['systemctl', '--version'], capture_output=True, text=True)
        out['systemd'] = res.stdout.splitlines()[0] if res.stdout else None
    return out


def private_ip(ec2):
    if ec2 and ec2.get('privateIp'):
        return ec2['privateIp']
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(('10.255.255.255', 1))           # no packet is sent; picks the outbound interface
            return sock.getsockname()[0]
    except OSError:
        return '127.0.0.1'


def storage():
    out = {}
    try:
        usage = shutil.disk_usage('/')
        out['root_bytes_total'], out['root_bytes_free'] = usage.total, usage.free
    except OSError:
        pass
    if sys.platform.startswith('linux') and shutil.which('lsblk'):
        res = subprocess.run(['lsblk', '-J', '-b', '-o', 'NAME,SIZE,TYPE,MODEL,ROTA'], capture_output=True, text=True)
        try:
            out['block_devices'] = json.loads(res.stdout).get('blockdevices')
        except ValueError:
            pass
    return out


def describe(python):
    ec2 = ec2_identity()
    return {'ec2': ec2, 'private_ip': private_ip(ec2), 'hostname_hash': p.sha256_bytes(platform.node().encode())[:12],
            'cpu': cpu_topology(), 'storage': storage(), 'software': software(python)}
