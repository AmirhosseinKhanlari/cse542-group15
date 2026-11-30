"""Pipeline code checkouts and Python environments, keyed by content, so one deployment can run plans that pin
different pipeline commits and package sets.

* Code: ``bundle()`` makes a shallow Git snapshot of one commit (tracked files only: ``results/`` and raw archives
  are excluded); ``checkout()`` verifies the bundle SHA-256, extracts it once per commit and checks that ``HEAD`` is
  the pinned commit and the tree is clean.
* Environments: a plan pins exact ``name==version`` requirements; ``ensure_env()`` builds one virtual environment per
  (package list, interpreter version) key and reuses it. Unpinned requirements are refused. The pins come from the
  repository's ``uv.lock`` (``locked_requirements()``: the submission names dependency groups) or, for archived
  submissions, from a pinned requirements file. Each built environment records its full ``pip freeze``.
"""
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from scheduler import protocol as p


class EnvError(RuntimeError):
    pass


def read_requirements(path):
    packages = []
    for raw in Path(path).read_text().splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if '==' not in line or line.startswith('-') or any(c in line for c in '<>~!;@ '):
            raise EnvError(f'{path}: requirement {line!r} is not pinned as name==version')
        packages.append(line)
    if not packages:
        raise EnvError(f'{path}: no requirements')
    return sorted(packages, key=str.lower)


# Target of the EC2 guests (Ubuntu 24.04 x86_64, system CPython 3.12): lock markers are evaluated for it, not for the
# machine that builds the plan.
GUEST_MARKERS = {'python_version': '3.12', 'python_full_version': '3.12.3', 'sys_platform': 'linux',
                 'platform_system': 'Linux', 'platform_machine': 'x86_64', 'os_name': 'posix',
                 'implementation_name': 'cpython', 'platform_python_implementation': 'CPython', 'extra': ''}


def locked_requirements(repo, groups=(), only_groups=False, markers=None, uv='uv'):
    """Exact ``name==version`` pins for the core dependencies plus ``groups`` (or only ``groups``) from the
    repository's uv.lock, transitive packages included, with environment markers evaluated for the guest."""
    try:
        from packaging.markers import Marker
    except ImportError:                  # minimal hosts: allowed only while the export carries no markers
        Marker = None
    cmd = [uv, 'export', '--frozen', '--no-hashes', '--no-header', '--no-annotate', '--no-emit-project']
    for g in groups:
        cmd += ['--only-group' if only_groups else '--group', g]
    res = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    if res.returncode:
        raise EnvError(f'uv export failed (is uv installed and uv.lock current?): {res.stderr.strip()[-800:]}')
    env = dict(GUEST_MARKERS, **(markers or {}))
    packages = []
    for raw in res.stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        req, _, marker = line.partition(';')
        if marker.strip():
            if Marker is None:
                raise EnvError(f'{line!r} has an environment marker; install packaging (python3-packaging)')
            if not Marker(marker.strip()).evaluate(env):
                continue
        req = req.strip()
        if '==' not in req or any(c in req for c in '<>~!@ '):
            raise EnvError(f'uv export produced an unpinned requirement {req!r}')
        packages.append(req)
    if not packages:
        raise EnvError('uv export produced no requirements')
    return sorted(packages, key=str.lower)


def env_key(packages, python_version=None, system_packages=()):
    version = python_version or '.'.join(map(str, sys.version_info[:2]))
    ident = {'packages': sorted(packages, key=str.lower), 'python': version}
    if system_packages:                      # keys of environments without system packages are unchanged
        ident['system_packages'] = sorted(system_packages)
    return p.sha256_bytes(p.canonical(ident))[:16]


def validate_system_packages(names):
    for name in names:
        if not all(c.isalnum() or c in '.+-=:~' for c in name) or name.startswith('-'):
            raise EnvError(f'system package {name!r}: Debian package name, optionally =version')
    return sorted(names)


def ensure_system_packages(names, log=print):
    """Install pinned Debian packages (Linux, root; EC2 guests) or verify they are present; return
    {package: installed version}. Missing packages on a host that cannot install them fail explicitly."""
    if not names:
        return {}
    import shutil
    if not shutil.which('dpkg-query'):
        raise EnvError(f'system packages {names} required but this host has no dpkg (not a Debian/Ubuntu guest)')
    def installed():
        out = {}
        for name in names:
            pkg = name.split('=', 1)[0]
            res = subprocess.run(['dpkg-query', '-W', '-f=${Status} ${Version}', pkg], capture_output=True, text=True)
            if res.returncode == 0 and res.stdout.startswith('install ok installed'):
                out[pkg] = res.stdout.split()[-1]
        return out
    have = installed()
    missing = [n for n in names if n.split('=', 1)[0] not in have or ('=' in n and have[n.split('=', 1)[0]] !=
                                                                         n.split('=', 1)[1])]
    if missing:
        if os.geteuid() != 0:
            raise EnvError(f'system packages {missing} are missing and this process cannot install them')
        log(f'installing system packages {missing}')
        env = {**os.environ, 'DEBIAN_FRONTEND': 'noninteractive'}
        subprocess.run(['apt-get', 'update', '-y'], check=True, capture_output=True, env=env)
        res = subprocess.run(['apt-get', 'install', '-y', '--no-install-recommends', *missing], capture_output=True,
                             text=True, env=env)
        if res.returncode:
            raise EnvError(f'apt-get install {missing} failed: {res.stderr[-1500:]}')
        have = installed()
        still = [n for n in names if n.split('=', 1)[0] not in have]
        if still:
            raise EnvError(f'system packages {still} still missing after installation')
    return have


def env_freeze(python):
    """Installed distributions of an environment built by ensure_env (``pip freeze --all``), or None."""
    path = Path(python).parent.parent / 'FREEZE.txt'
    return sorted(path.read_text().split()) if path.exists() else None


def ensure_env(root, packages, base_python=None, log=print, system_packages=()):
    """Path of the interpreter of a virtual environment with exactly these pinned packages (built once)."""
    base_python = base_python or sys.executable
    version = subprocess.run([base_python, '-c', 'import sys; print("%d.%d" % sys.version_info[:2])'],
                             capture_output=True, text=True, check=True).stdout.strip()
    key = env_key(packages, version, system_packages)
    root = Path(root)
    target = root / key
    python = target / 'bin' / 'python'
    if (target / 'READY').exists():
        return str(python), key, False
    # Virtual environments hold absolute paths, so build in place; READY is written last and an unfinished
    # directory (no READY) is discarded and rebuilt. One process per host builds environments (the worker loop).
    if target.exists():
        shutil.rmtree(target)
    root.mkdir(parents=True, exist_ok=True)
    try:
        log(f'building environment {key} ({len(packages)} pinned packages)')
        subprocess.run([base_python, '-m', 'venv', str(target)], check=True)
        reqs = target / 'requirements.txt'
        reqs.write_text('\n'.join(packages) + '\n')
        res = subprocess.run([str(python), '-m', 'pip', 'install', '--disable-pip-version-check', '--no-input',
                              '-r', str(reqs)], capture_output=True, text=True)
        if res.returncode:
            raise EnvError(f'pip install failed for environment {key}: {res.stderr[-2000:]}')
        freeze = subprocess.run([str(python), '-m', 'pip', 'freeze', '--all'], capture_output=True, text=True).stdout
        (target / 'FREEZE.txt').write_text(freeze)      # every installed distribution, transitive ones included
        (target / 'READY').write_text(p.dumps({'key': key, 'python': version, 'packages': packages}).decode())
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return str(python), key, True


def _git(repo, *args, check=True):
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=check).stdout.strip()


def bundle(repo, commit, out_path):
    """Shallow single-commit snapshot of `commit` as a .tar.gz (top-level directory `repo/`); returns its SHA-256."""
    with tempfile.TemporaryDirectory(prefix='runner-bundle-') as tmp:
        clone = Path(tmp) / 'repo'
        subprocess.run(['git', 'init', '-q', str(clone)], check=True)
        subprocess.run(['git', '-C', str(clone), 'fetch', '-q', '--depth=1', '--no-tags',
                        '--upload-pack=git -c uploadpack.allowAnySHA1InWant=true upload-pack',
                        f'file://{Path(repo).resolve()}', commit], check=True)
        subprocess.run(['git', '-C', str(clone), '-c', 'advice.detachedHead=false', 'checkout', '-q', 'FETCH_HEAD'],
                       check=True)
        if _git(clone, 'rev-parse', 'HEAD') != commit:
            raise EnvError('bundled commit differs from the requested commit')
        with tarfile.open(out_path, 'w:gz') as tar:
            tar.add(clone, arcname='repo')
    return p.sha256_file(out_path)


def checkout(bundle_path, bundle_sha256, commit, root):
    """Extract a verified bundle once per commit; return the repository path."""
    root = Path(root)
    target = root / commit
    if (target / 'READY').exists():
        return target / 'repo'
    if p.sha256_file(bundle_path) != bundle_sha256:
        raise EnvError(f'code bundle SHA-256 differs from the pinned {bundle_sha256}')
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{commit[:12]}.extract-', dir=root))
    with tarfile.open(bundle_path) as tar:
        tar.extractall(work, filter='data')
    repo = work / 'repo'
    if _git(repo, 'rev-parse', 'HEAD') != commit:
        raise EnvError(f'bundle HEAD is not the pinned commit {commit}')
    if _git(repo, 'status', '--porcelain'):
        raise EnvError('bundle checkout is not clean')
    (work / 'READY').write_text(commit + '\n')
    try:
        os.rename(work, target)
    except OSError:
        shutil.rmtree(work, ignore_errors=True)
        if not (target / 'READY').exists():
            raise
    return target / 'repo'
