"""Read-only probe: per-day row order vs ID, per-day APP/PPI_LEN distributions. Prints JSON."""
import json, sys
import numpy as np, tables
tables.set_blosc_max_threads(1)
path = sys.argv[1]
CH = 200_000
out = {}
with tables.open_file(path, 'r') as h5:
    for t in sorted(h5.walk_nodes('/', classname='Table'), key=lambda t: t._v_pathname):
        day = t._v_pathname.rsplit('/', 1)[1]
        n = t.nrows
        ids = np.empty(n, np.uint32); app = np.empty(n, np.int16); ln = np.empty(n, np.uint16)
        for a in range(0, n, CH):
            b = min(n, a + CH)
            ids[a:b] = t.read(a, b, field='ID'); app[a:b] = t.read(a, b, field='APP'); ln[a:b] = t.read(a, b, field='PPI_LEN')
        d = np.diff(ids.astype(np.int64))
        # longest run of the same APP in row order (clustering of labels by row order)
        change = np.flatnonzero(np.diff(app) != 0)
        runs = np.diff(np.concatenate([[-1], change, [n - 1]]))
        # label autocorrelation: P(app[i]==app[i+1]) vs expectation under random order
        p = np.bincount(app - app.min()) / n
        out[day] = {'rows': int(n), 'id_min': int(ids.min()), 'id_max': int(ids.max()),
                    'id_increasing_frac': float((d > 0).mean()), 'id_sorted': bool((d > 0).all()),
                    'same_app_adjacent': float((app[1:] == app[:-1]).mean()), 'same_app_expected_random': float((p ** 2).sum()),
                    'max_app_run': int(runs.max()), 'ppi_len_mean': float(ln.mean()), 'ppi_len_30_frac': float((ln == 30).mean()),
                    'app_counts': {int(k): int(v) for k, v in zip(*np.unique(app, return_counts=True))}}
print(json.dumps(out))
