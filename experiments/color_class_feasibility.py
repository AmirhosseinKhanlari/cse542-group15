"""Measure exact posting-list redundancy; no retrieval index or Random Forest execution."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from drift_detection.drift_psi import bin_indices
from experiments import feature_overlap_feasibility as original
from pipeline.app_groups import AppGroups
from pipeline.provenance import file_sha256 as sha
from pipeline.reserve import check_not_reserved

POPULATION = Path('splits/feature_overlap_feasibility.json')
ARCHIVE = Path('results/feature_overlap_feasibility_20261125/windows.json')
ARCHIVE_HASH = 'f952dc1b7b8845e512c37f909ab7cd255a008119595fa57cc0765de09c2737a9'
SIZES = (250, 500, 1000, 4000, 16000)


def measure(reference, queries, bin_counts):
    """Count byte-identical sorted uint32 lists and within-query opportunities for reuse."""
    lengths, colors = {}, {}
    classes = {}
    for f, bins in enumerate(bin_counts):
        for b in range(bins):
            posting = np.flatnonzero(reference[:, f] == b).astype('<u4')
            if not len(posting):
                continue
            # Dict keys are the entire canonical list, not digests alone: key equality checks every byte.
            key = posting.tobytes()
            token = (f, b)
            colors[token] = classes.setdefault(key, len(classes))
            lengths[token] = len(posting)
    frequency = Counter(colors.values())
    duplicate_query_counts = Counter()
    ordinary_traversals = grouped_traversals = ordinary_entries = grouped_entries = 0
    for query in queries:
        matched = [token for token in enumerate(query) if token in colors]
        once = {colors[t]: lengths[t] for t in matched}
        reuse = len(matched) - len(once)
        duplicate_query_counts[reuse] += 1
        ordinary_traversals += len(matched)
        grouped_traversals += len(once)
        ordinary_entries += sum(lengths[t] for t in matched)
        grouped_entries += sum(once.values())
    conventional = 4 * (sum(lengths.values()) + sum(bin_counts) + 1)
    unique_bytes = sum(map(len, classes))
    class_offsets = 4 * (len(classes) + 1)
    token_map = 4 * sum(bin_counts)
    qs = [0, 25, 50, 75, 90, 99, 100]
    return {'nonempty': len(colors), 'unique': len(classes), 'duplicate_excess': len(colors) - len(classes),
            'lists_in_shared_classes': sum(n for n in frequency.values() if n > 1),
            'class_size_distribution': dict(Counter(frequency.values())),
            'length_percentiles': dict(zip(qs, np.percentile(list(lengths.values()), qs).tolist())),
            'conventional_bytes': conventional, 'color_bytes': unique_bytes + class_offsets + token_map,
            'color_components_bytes': {'row_ids': unique_bytes, 'offsets': class_offsets, 'token_to_color': token_map},
            'traversals': [ordinary_traversals, grouped_traversals], 'entries_visited': [ordinary_entries, grouped_entries],
            'query_reuse_histogram': dict(sorted(duplicate_query_counts.items()))}


def workload(max_rows=16000):
    cfg = json.loads(original.CONFIG.read_text())
    man = json.loads(POPULATION.read_text())
    store = original.STORE
    meta = json.loads((store / 'manifest.json').read_text())
    groups = AppGroups.load(original.GROUPS)
    refpath = original.REFERENCE / 'reference.json'
    paths = [(original.CONFIG, man['config_sha256']), (original.GROUPS, man['groups_sha256']),
             (store / 'manifest.json', man['store_manifest_sha256']), (refpath, cfg['reference_bins_sha256']),
             (ARCHIVE, ARCHIVE_HASH)]
    for path, expected in paths:
        if sha(path) != expected:
            raise ValueError(f'artifact hash mismatch: {path}')
    if meta['data'] != groups.dataset_sha256 or meta['plan'] != cfg['plan_sha256']:
        raise ValueError('staged provenance mismatch')
    reference = json.loads(refpath.read_text())
    keys = [(r, t) for r in ('reference', 'calibration', 'evaluation') for t in ('bold', 'b17', 'adware')]
    keys.append(('unknown', 'unknown'))
    # Original sampling order/seeds, using zero placeholders instead of loading probabilities.
    pools = {k: original.Reservoir(cfg['unknown_max_flows'] if k[0] == 'unknown' else cfg['pool_max_flows'],
                                   cfg['seed'] + i) for i, k in enumerate(keys)}
    for batch, expected in enumerate(meta['shards']):
        path = store / f'{batch}.parquet'
        if sha(path) != expected:
            raise ValueError('staged shard changed')
        parquet = pq.ParquetFile(path)
        caps = parquet.read(columns=['cap'], use_threads=False)['cap'].to_pylist()
        check_not_reserved(caps)
        if not set(caps) <= groups.replay:
            raise ValueError('non-development shard')
        ids, x, _, apps, _, _ = original.read_block(path, groups)
        bins = bin_indices(reference, pd.DataFrame(x, columns=original.FEATURE_COLUMNS))
        for key in keys:
            select = np.array([(man['roles'][a], man['types'][c]) == key for a, c in zip(apps, caps)])
            pools[key].add(bins[select], np.zeros(select.sum()), ids[select])
    rng = np.random.default_rng(cfg['seed'])
    benign, adware = (original.draw(pools['reference', kind], n, rng) for kind, n in [('bold', 900), ('adware', 100)])

    def window(role, kind, n):
        return original.make_window({k: pools[role, k] for k in ('bold', 'b17')}, pools[role, 'adware'],
                                    pools['unknown', 'unknown'], n, cfg, rng, kind)

    for _ in range(2 * cfg['calibration_windows']):
        window('calibration', 'bold', 0)
    queries, hashes = [], []
    for kind in ('bold', 'b17'):
        for n in cfg['unknown_adware_flows']:
            for _ in range(cfg['windows_per_condition']):
                bins, _, ids = window('evaluation', kind, n)
                queries.append(bins)
                hashes.append(hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest())
    if hashes != [r['row_ids_sha256'] for r in json.loads(ARCHIVE.read_text())]:
        raise ValueError('query order does not match the archived experiment')
    # At >1000 extend each class prefix from its reservoir, without reusing any additional source IDs.
    rng = np.random.default_rng(cfg['seed'] + 100)
    extensions = []
    for kind, base, n in [('bold', benign, 14400), ('adware', adware, 1600)]:
        pool = pools['reference', kind]
        candidates = np.flatnonzero(~np.isin(pool.ids, base[2]))
        take = rng.choice(candidates, n - len(base[0]), replace=False)
        extensions.append((np.concatenate([base[0], pool.b[take]]), np.r_[base[2], pool.ids[take]]))
    if max_rows > 16000:
        # Draw only after constructing both original prefixes, preserving their exact row order.
        sizes = (max_rows - max_rows // 10, max_rows // 10)
        for i, (kind, target) in enumerate(zip(('bold', 'adware'), sizes)):
            base = extensions[i]
            pool = pools['reference', kind]
            candidates = np.flatnonzero(~np.isin(pool.ids, base[1]))
            take = rng.choice(candidates, target - len(base[0]), replace=False)
            extensions[i] = (np.concatenate([base[0], pool.b[take]]), np.r_[base[1], pool.ids[take]])
    return extensions, np.concatenate(queries), [len(v['expected']) for v in reference.values()]


def run(output):
    if os.environ.get('CSE542_ALLOW_FINAL_TEST') or Path(output).exists():
        raise ValueError('reserve override or existing output')
    start = time.perf_counter()
    (benign, adware), queries, counts = workload()
    sizes = {}
    for n in SIZES:
        k = n // 10
        reference = np.concatenate([benign[0][:n-k], adware[0][:k]])
        sizes[n] = measure(reference, queries, counts)
        sizes[n]['distinct_reference_source_ids'] = len(np.unique(np.r_[benign[1][:n-k], adware[1][:k]]))
        sizes[n]['reference_missing_cells'] = int((reference < 0).sum())
    report = {'sizes': sizes, 'query_rows': len(queries), 'query_missing_cells': int((queries < 0).sum()),
              'token_slots': sum(counts), 'population_sha256': sha(POPULATION), 'query_archive_sha256': ARCHIVE_HASH,
              'runtime_seconds': time.perf_counter() - start,
              'process_peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == 'darwin' else 1024)}
    Path(output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    run(parser.parse_args().output)
