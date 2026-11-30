"""Object stores with the two operations the protocol needs beyond get/put/list: create-only writes and
checksummed uploads.

* ``S3Store``: ``put(..., create_only=True)`` uses S3 conditional writes (``If-None-Match: *``); every upload
  carries a full-object SHA-256 checksum that S3 verifies on receipt.
* ``LocalStore``: a directory with the same semantics (create-only via ``os.link``), used by tests and by
  ``python -m scheduler local``.

``open_store('s3://bucket/prefix')`` or ``open_store('/path')``. For tests, ``CSE542_RUNNER_BUCKET_ROOT=/dir``
maps ``s3://bucket/key`` to ``/dir/bucket/key`` so S3-addressed inputs can be served from a directory.
"""
import base64
import os
import tempfile
from pathlib import Path

from scheduler import protocol as p

MULTIPART_BYTES = 64 * 2**20
TMP_PREFIX = '.cse542-runner-tmp-'


class Store:
    uri = None

    def put(self, key, data, create_only=False):
        raise NotImplementedError

    def get(self, key):
        raise NotImplementedError

    def list(self, prefix=''):
        raise NotImplementedError

    def put_file(self, key, path, create_only=False):
        return self.put(key, Path(path).read_bytes(), create_only=create_only)

    def get_file(self, key, path):
        data = self.get(key)
        if data is None:
            return False
        _atomic_write(Path(path), data)
        return True

    def child(self, prefix):
        raise NotImplementedError

    def put_json(self, key, obj, create_only=False):
        return self.put(key, p.dumps(obj), create_only=create_only)

    def get_json(self, key):
        data = self.get(key)
        return None if data is None else p.loads(data)

    def exists(self, key):
        return self.get(key) is not None


def _atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=TMP_PREFIX)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class LocalStore(Store):
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.uri = str(self.root)

    def _path(self, key):
        return self.root / p.safe_relative(key)

    def put(self, key, data, create_only=False):
        path = self._path(key)
        if not create_only:
            _atomic_write(path, data)
            return True
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=TMP_PREFIX)
        try:
            with os.fdopen(fd, 'wb') as out:
                out.write(data)
            os.link(tmp, path)                       # atomic create-if-absent
            return True
        except FileExistsError:
            return False
        finally:
            Path(tmp).unlink(missing_ok=True)

    def get(self, key):
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            return None

    def list(self, prefix=''):
        base = self.root
        if not base.exists():
            return []
        out = []
        for path in base.rglob('*'):
            if path.is_file() and not path.name.startswith(TMP_PREFIX):
                key = path.relative_to(base).as_posix()
                if key.startswith(prefix):
                    out.append(key)
        return sorted(out)

    def child(self, prefix):
        return LocalStore(self.root / prefix.strip('/'))


class S3Store(Store):
    def __init__(self, bucket, prefix='', client=None):
        self.bucket, self.prefix = bucket, prefix.strip('/')
        self.uri = f's3://{bucket}/{self.prefix}'.rstrip('/')
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from pipeline.optional import require
            boto3 = require('boto3', 'aws', 'the S3 result store')
            from botocore.config import Config
            region = os.environ.get('AWS_REGION') or os.environ.get('AWS_DEFAULT_REGION')
            self._client = boto3.client('s3', region_name=region,
                                        config=Config(retries={'mode': 'standard', 'max_attempts': 10}))
        return self._client

    def _key(self, key):
        p.safe_relative(key)
        return f'{self.prefix}/{key}' if self.prefix else key

    @staticmethod
    def _code(exc):
        return exc.response.get('Error', {}).get('Code'), exc.response.get('ResponseMetadata', {}).get('HTTPStatusCode')

    def put(self, key, data, create_only=False):
        from botocore.exceptions import ClientError
        args = {'Bucket': self.bucket, 'Key': self._key(key), 'Body': data,
                'ChecksumSHA256': base64.b64encode(bytes.fromhex(p.sha256_bytes(data))).decode()}
        if create_only:
            args['IfNoneMatch'] = '*'
        for attempt in range(3):
            try:
                self.client.put_object(**args)
                return True
            except ClientError as exc:
                code, status = self._code(exc)
                if create_only and (status == 412 or code == 'PreconditionFailed'):
                    return False
                if create_only and (status == 409 or code == 'ConditionalRequestConflict') and attempt < 2:
                    continue                          # concurrent conditional write in flight: re-evaluate
                raise
        return False

    def put_file(self, key, path, create_only=False):
        path = Path(path)
        if path.stat().st_size <= MULTIPART_BYTES:
            return self.put(key, path.read_bytes(), create_only=create_only)
        if create_only:
            raise ValueError('create-only uploads are limited to single-part objects')
        self.client.upload_file(str(path), self.bucket, self._key(key), ExtraArgs={'ChecksumAlgorithm': 'SHA256'})
        return True

    def get(self, key):
        from botocore.exceptions import ClientError
        try:
            return self.client.get_object(Bucket=self.bucket, Key=self._key(key))['Body'].read()
        except ClientError as exc:
            code, status = self._code(exc)
            if code in ('NoSuchKey', '404') or status == 404:
                return None
            raise

    def get_file(self, key, path):
        from botocore.exceptions import ClientError
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=TMP_PREFIX)
        os.close(fd)
        try:
            self.client.download_file(self.bucket, self._key(key), tmp)
            os.replace(tmp, path)
            return True
        except ClientError as exc:
            code, status = self._code(exc)
            if code in ('NoSuchKey', '404') or status == 404:
                return False
            raise
        finally:
            Path(tmp).unlink(missing_ok=True)

    def list(self, prefix=''):
        if prefix and (prefix.startswith('/') or '..' in prefix.split('/')):
            raise ValueError(f'unsafe list prefix {prefix!r}')
        base = self.prefix + '/' if self.prefix else ''
        full = base + prefix
        strip = len(self.prefix) + 1 if self.prefix else 0
        keys = []
        for page in self.client.get_paginator('list_objects_v2').paginate(Bucket=self.bucket, Prefix=full):
            keys += [item['Key'][strip:] for item in page.get('Contents', [])]
        return sorted(keys)

    def child(self, prefix):
        return S3Store(self.bucket, f'{self.prefix}/{prefix.strip("/")}'.strip('/'), client=self._client)


def open_store(uri):
    uri = str(uri)
    if uri.startswith('s3://'):
        bucket, _, prefix = uri[5:].partition('/')
        override = os.environ.get('CSE542_RUNNER_BUCKET_ROOT')
        if override:
            return LocalStore(Path(override) / bucket / prefix)
        return S3Store(bucket, prefix)
    if uri.startswith('file://'):
        uri = uri[7:]
    return LocalStore(uri)


def split_s3(uri):
    """('bucket', 'key') of an s3:// URI."""
    if not uri.startswith('s3://'):
        raise ValueError(f'not an s3:// URI: {uri}')
    bucket, _, key = uri[5:].partition('/')
    return bucket, key
