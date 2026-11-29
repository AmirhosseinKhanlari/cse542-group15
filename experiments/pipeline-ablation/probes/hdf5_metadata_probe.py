"""Read-only: every HDF5 node, attributes, column descriptions; is CATEGORY a function of APP?"""
import json, sys
import numpy as np, tables
tables.set_blosc_max_threads(1)
out = {'nodes': [], 'app_to_categories': {}}
with tables.open_file(sys.argv[1], 'r') as h5:
    out['root_attrs'] = {k: str(h5.root._v_attrs[k]) for k in h5.root._v_attrs._f_list('all')}
    for node in h5.walk_nodes('/'):
        rec = {'path': node._v_pathname, 'class': type(node).__name__,
               'attrs': {k: str(node._v_attrs[k])[:200] for k in node._v_attrs._f_list('user')}}
        if isinstance(node, tables.Table):
            rec['colnames'] = node.colnames
            rec['indexed'] = [c for c in node.colnames if node.cols._f_col(c).is_indexed]
        out['nodes'].append(rec)
    pairs = set()
    for t in h5.walk_nodes('/', classname='Table'):
        for a in range(0, t.nrows, 500_000):
            b = min(t.nrows, a + 500_000)
            app = t.read(a, b, field='APP').astype(np.int64); cat = t.read(a, b, field='CATEGORY').astype(np.int64)
            pairs |= set(zip(*np.unique(np.stack([app, cat]), axis=1).tolist()))
    m = {}
    for a, c in pairs: m.setdefault(a, set()).add(c)
    out['apps'] = len(m); out['apps_with_multiple_categories'] = sorted(a for a, cs in m.items() if len(cs) > 1)
print(json.dumps(out, default=str))
