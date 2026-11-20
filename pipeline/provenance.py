"""Small helpers that record what produced a result: file hashes and the code version."""
import hashlib
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def file_sha256(path):
    """SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def code_version():
    """{'commit': HEAD hash, 'dirty': uncommitted changes present}; None values outside a Git checkout."""
    def git(*args):
        result = subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    try:
        return {'commit': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain'))}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}
