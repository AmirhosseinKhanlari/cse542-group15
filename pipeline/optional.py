"""Lazy imports of optional backends with an actionable error (dependency groups of pyproject.toml / uv.lock).

    boto3 = require('boto3', 'aws', 'the S3 result store')

The core install (`uv sync --frozen`) has no FAISS, PySpark, boto3, LightGBM or matplotlib; each backend imports its
package only when used and, if it is missing, names the uv group that provides it.
"""
import importlib

GROUPS = {'aws': 'boto3/botocore', 'faiss': 'faiss-cpu', 'spark': 'pyspark (and Java 17)', 'analysis': 'matplotlib',
          'lightgbm': 'lightgbm'}


class MissingOptionalDependency(ImportError):
    pass


def require(module, group, purpose):
    """Import `module` or raise MissingOptionalDependency telling how to install dependency group `group`."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingOptionalDependency(
            f"{purpose} needs the optional package '{module.split('.')[0]}' (dependency group '{group}': "
            f"{GROUPS.get(group, group)}). Install it with: uv sync --frozen --group {group}") from exc
