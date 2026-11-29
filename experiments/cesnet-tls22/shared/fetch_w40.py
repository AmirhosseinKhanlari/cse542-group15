"""Range-fetch only the licensed W-2021-40 flow members from the official Zenodo ZIP.

Downloads compressed CSV members directly to a caller-selected data directory. It never keeps
whole ZIP or decompressed flow tables in memory and does not upload source archives.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import ssl
import struct
import urllib.request

import certifi

TLS = ssl.create_default_context(cafile=certifi.where())
import zlib

URL = 'https://zenodo.org/records/10610895/files/cesnet-tls22.zip?download=1'
SIZE = 9_482_192_513
ZIP_MD5 = '5b15a7543ef71c3e64efde5d5cf08e08'


def fetch_range(start, end):
    req = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end}'})
    with urllib.request.urlopen(req, timeout=120, context=TLS) as response:
        content_range = response.headers.get('Content-Range', '')
        if response.status != 206 or not content_range.startswith(f'bytes {start}-{end}/'):
            raise RuntimeError(f'expected byte range {start}-{end}, got HTTP {response.status} {content_range!r}')
        return response.read()


def entries():
    tail_start = SIZE - 65_536
    tail = fetch_range(tail_start, SIZE - 1)
    eocd = tail.rfind(b'PK\x05\x06')
    if eocd < 0:
        raise ValueError('ZIP end-of-central-directory not found')
    locator = tail.rfind(b'PK\x06\x07', 0, eocd)
    if locator < 0:
        raise ValueError('ZIP64 locator not found')
    _, disk, zip64_offset, disks = struct.unpack_from('<4sLQL', tail, locator)
    if disk != 0 or disks != 1:
        raise ValueError('multi-disk ZIP is unsupported')
    zip64 = fetch_range(zip64_offset, zip64_offset + 55)
    if zip64[:4] != b'PK\x06\x06':
        raise ValueError('ZIP64 directory record not found')
    fields = struct.unpack_from('<4sQ2H2L4Q', zip64)
    count, cd_size, cd_offset = fields[-3:]
    cd = fetch_range(cd_offset, cd_offset + cd_size - 1)
    out = {}
    pos = 0
    while pos < len(cd):
        if cd[pos:pos + 4] != b'PK\x01\x02':
            raise ValueError(f'bad central-directory signature at byte {pos}')
        v = struct.unpack_from('<4s6H3L5H2L', cd, pos)
        method, crc, csize, usize = v[4], v[7], v[8], v[9]
        name_len, extra_len, comment_len = v[10:13]
        local_offset = v[-1]
        name = cd[pos + 46:pos + 46 + name_len].decode('utf-8')
        extra = cd[pos + 46 + name_len:pos + 46 + name_len + extra_len]
        if csize == 0xffffffff or usize == 0xffffffff or local_offset == 0xffffffff:
            i = 0
            while i < len(extra):
                ident, length = struct.unpack_from('<HH', extra, i)
                value = extra[i + 4:i + 4 + length]
                i += 4 + length
                if ident == 1:
                    j = 0
                    if usize == 0xffffffff:
                        usize = struct.unpack_from('<Q', value, j)[0]; j += 8
                    if csize == 0xffffffff:
                        csize = struct.unpack_from('<Q', value, j)[0]; j += 8
                    if local_offset == 0xffffffff:
                        local_offset = struct.unpack_from('<Q', value, j)[0]
        out[name] = dict(method=method, crc32=crc, compressed_bytes=csize,
                         uncompressed_bytes=usize, local_offset=local_offset)
        pos += 46 + name_len + extra_len + comment_len
    if len(out) != count:
        raise ValueError(f'ZIP directory count mismatch: {len(out)} != {count}')
    return out


def download_member(name, meta, root):
    if meta['method'] != 0:
        raise ValueError(f'{name}: expected ZIP-stored gzip member, got method {meta["method"]}')
    local = fetch_range(meta['local_offset'], meta['local_offset'] + 29)
    if local[:4] != b'PK\x03\x04':
        raise ValueError(f'{name}: bad local ZIP header')
    name_len, extra_len = struct.unpack_from('<HH', local, 26)
    start = meta['local_offset'] + 30 + name_len + extra_len
    stop = start + meta['compressed_bytes'] - 1
    target = root / Path(name).name
    partial = target.with_suffix(target.suffix + '.partial')
    if target.exists():
        if target.stat().st_size == meta['compressed_bytes']:
            # Re-hash and check gzip/ZIP integrity before reusing local data.
            pass
        else:
            raise ValueError(f'existing file has wrong size: {target}')
    else:
        crc = 0
        digest = hashlib.sha256()
        request = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{stop}'})
        with urllib.request.urlopen(request, timeout=120, context=TLS) as response, partial.open('wb') as out:
            cr = response.headers.get('Content-Range', '')
            if response.status != 206 or not cr.startswith(f'bytes {start}-{stop}/'):
                raise RuntimeError(f'{name}: unexpected range response {response.status} {cr!r}')
            while block := response.read(8 * 1024 * 1024):
                out.write(block)
                crc = zlib.crc32(block, crc)
                digest.update(block)
        if partial.stat().st_size != meta['compressed_bytes'] or crc & 0xffffffff != meta['crc32']:
            raise ValueError(f'{name}: ZIP member size or CRC32 mismatch')
        partial.replace(target)
    digest = hashlib.sha256()
    crc = 0
    with target.open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
            crc = zlib.crc32(block, crc)
    if crc & 0xffffffff != meta['crc32']:
        raise ValueError(f'{name}: ZIP member CRC32 mismatch')
    # GzipFile reads in fixed-size buffers and checks its own trailer CRC/length.
    with gzip.open(target, 'rb') as stream:
        while stream.read(8 * 1024 * 1024):
            pass
    return dict(name=name, path=str(target), zip_member_bytes=target.stat().st_size,
                zip_crc32=f'{crc & 0xffffffff:08x}',
                sha256=digest.hexdigest())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    files = entries()
    history_days = {'20211004', '20211005', '20211006', '20211009'}
    selected = [(name, meta) for name, meta in sorted(files.items())
                if name.startswith('W-2021-40/') and name.endswith('.csv.gz')
                and any(f'flows-{day}.csv.gz' in name for day in history_days)]
    if len(selected) != 4:
        raise SystemExit(f'expected four H-partition W40 members, found {len(selected)}')
    records = [download_member(name, meta, a.out) for name, meta in selected]
    report = dict(source_url=URL.split('?')[0], doi='10.5281/zenodo.10610895', license='CC BY 4.0',
                  zip_bytes=SIZE, published_zip_md5=ZIP_MD5, note='Only selected W40 members fetched by HTTP range; full ZIP MD5 is not asserted.', files=records)
    (a.out / 'fetch-manifest.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, indent=2))