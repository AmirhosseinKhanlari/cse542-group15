import subprocess, sys, numpy as np
binary, stage = sys.argv[1], sys.argv[2]
grid = '1:5/128:5/1000:5/1:57/128:57/1000:57'
oracle = np.load(f'{stage}/4000_knn_votes.npy')
ok = True
for m in ('histogram', 'partition', 'bitmap-histogram', 'color-bitmap-histogram', 'bitmap-histogram-kstop',
          'color-bitmap-histogram-kstop', 'weighted-histogram', 'weighted-histogram-vectors'):
    out = f'/tmp/votes_{m}.npy'
    p = subprocess.run([binary, 'worker', 'knn', m, stage, '4000', grid, '0', out], capture_output=True, text=True)
    if p.returncode:
        print(m, 'FAILED', p.stderr[-300:]); ok = False; continue
    v = np.load(out); eq = np.array_equal(v, oracle); ok &= eq
    cls = [l for l in p.stdout.splitlines() if l.startswith(('classes ', 'distinct_rows ', 'kstop_levels '))]
    print(m, v.shape, 'equal to certified oracle:', eq, cls)
print('ALL EQUAL' if ok else 'MISMATCH')
