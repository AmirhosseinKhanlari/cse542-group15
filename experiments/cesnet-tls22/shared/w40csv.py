"""Bounded-memory reader for full CESNET-TLS22 W40 ``flows-*.csv.gz`` members.

Each chunk is converted to the structured dtype of the XS HDF5 day tables so that the existing
``cesnet_tls22_prepare.project`` and ``drift_psi.bin_indices`` apply unchanged. Numeric columns are
cast to the XS storage dtypes (for example DURATION/PPI as float32) *before* binning; equality with
the XS bins on overlapping IDs is checked by ``prepare_w40.py overlap``, not assumed.
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

PPI_LEN = 30
# XS storage dtypes (from CESNET-TLS22-XS.h5 /flows/D* coldtypes); APP/CATEGORY stay strings here.
NUMERIC = {
    'ID': np.uint32, 'BYTES': np.uint64, 'BYTES_REV': np.uint64, 'PACKETS': np.uint32,
    'PACKETS_REV': np.uint32, 'DURATION': np.float32, 'PPI_LEN': np.uint16,
    'PPI_DURATION': np.float32, 'PPI_ROUNDTRIPS': np.uint16, 'TCP_FLAGS': np.uint8,
    'TCP_FLAGS_REV': np.uint8,
}
FLAGS = tuple(f'FLAG_{f}{s}' for f in ('CWR', 'ECE', 'URG', 'ACK', 'PSH', 'RST', 'SYN', 'FIN')
              for s in ('', '_REV'))
HEADER = ('ID,BYTES,BYTES_REV,PACKETS,PACKETS_REV,DURATION,PPI,PPI_LEN,PPI_DURATION,PPI_ROUNDTRIPS,'
          'APP,CATEGORY,TCP_FLAGS,TCP_FLAGS_REV,' + ','.join(FLAGS))


def record_dtype():
    fields = [(c, NUMERIC[c]) for c in ('ID', 'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'DURATION')]
    fields.append(('PPI', np.float32, (3, PPI_LEN)))
    fields += [(c, NUMERIC[c]) for c in ('PPI_LEN', 'PPI_DURATION', 'PPI_ROUNDTRIPS', 'TCP_FLAGS', 'TCP_FLAGS_REV')]
    fields += [(f, np.bool_) for f in FLAGS]
    return np.dtype(fields)


def parse_ppi(strings, lengths):
    """'[[ipt..],[dir..],[size..]]' -> float32 [n, 3, 30], zero padded like XS."""
    out = np.zeros((len(strings), 3, PPI_LEN), np.float32)
    flat = ','.join(strings).replace('[', '').replace(']', '').replace(' ', '')
    values = np.array(flat.split(','), dtype=np.float64) if flat else np.empty(0)
    n = np.asarray(lengths, np.int64)
    if (n < 0).any() or (n > PPI_LEN).any() or values.size != 3 * int(n.sum()):
        raise ValueError('PPI length does not match its serialized array')
    pos = 0
    for i, k in enumerate(n.tolist()):
        if k:
            out[i, :, :k] = values[pos:pos + 3 * k].reshape(3, k)
            pos += 3 * k
    return out


def chunks(path, rows):
    """Yield (records, app[str], category[str], first_line_index) with at most ``rows`` rows per chunk."""
    with gzip.open(Path(path), 'rt', newline='') as stream:
        if stream.readline().rstrip('\r\n') != HEADER:
            raise ValueError(f'unexpected CSV header: {path}')
        dtypes = {c: 'string' for c in ('PPI', 'APP', 'CATEGORY')}
        dtypes.update({c: 'int64' for c in NUMERIC if c not in ('DURATION', 'PPI_DURATION')})
        dtypes.update({'DURATION': 'float64', 'PPI_DURATION': 'float64'})
        dtypes.update({f: 'int8' for f in FLAGS})
        reader = pd.read_csv(stream, names=HEADER.split(','), header=None, dtype=dtypes, chunksize=rows,
                             na_filter=True, engine='c')
        first = 0
        for frame in reader:
            if frame.isna().to_numpy().any():
                raise ValueError(f'missing values in {path} near data row {first}')
            rec = np.empty(len(frame), record_dtype())
            for c, t in NUMERIC.items():
                v = frame[c].to_numpy()
                if np.issubdtype(t, np.integer):
                    info = np.iinfo(t)
                    if (v < info.min).any() or (v > info.max).any():
                        raise ValueError(f'{c} outside XS dtype range')
                rec[c] = v.astype(t)
            for f in FLAGS:
                v = frame[f].to_numpy()
                if ((v != 0) & (v != 1)).any():
                    raise ValueError(f'{f} is not boolean')
                rec[f] = v.astype(bool)
            rec['PPI'] = parse_ppi(frame['PPI'].tolist(), frame['PPI_LEN'].to_numpy())
            yield rec, frame['APP'].to_numpy(dtype=object), frame['CATEGORY'].to_numpy(dtype=object), first
            first += len(frame)
