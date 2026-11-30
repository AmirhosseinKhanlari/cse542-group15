"""MST exact symmetric-difference feasibility on already verified binned development arrays."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree

from experiments.benchmark_flow_retrieval import SIZES, guard, load, sha
from pipeline.flow_retrieval import InvertedIndex

POPCOUNT = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def tree(index):
    """Complete graph on unique postings; Prim/Kruskal tree from exact packed-bit XOR counts."""
    k = len(index.offsets) - 1
    width = (index.rows + 7) // 8
    bits = np.zeros((k, width), np.uint8)
    for i in range(k):
        a,b = index.offsets[i:i+2]
        ids = index.values[a:b]
        np.bitwise_or.at(bits[i], ids // 8, (1 << (ids % 8)).astype(np.uint8))
    weights = np.empty((k, k), np.int64)
    for i in range(k):
        weights[i] = POPCOUNT[np.bitwise_xor(bits, bits[i])].sum(axis=1, dtype=np.int64)
    if k and ((weights + np.eye(k, dtype=np.int64)) == 0).any():
        raise ValueError('nonempty unique classes unexpectedly identical')
    edges = minimum_spanning_tree(weights).tocoo()
    adj = [[] for _ in range(k)]
    for a,b in zip(edges.row, edges.col):
        adj[a].append(int(b)); adj[b].append(int(a))
    parents = np.full(k, -2, dtype=np.int32)
    if k:
        parents[0] = -1; stack = [0]
        while stack:
            node = stack.pop()
            for child in sorted(adj[node]):
                if parents[child] == -2:
                    parents[child] = node; stack.append(child)
        if (parents == -2).any(): raise ValueError('disconnected tree')
    return parents, weights


def feasibility(index):
    parents, weights = tree(index)
    root = int(index.offsets[1] - index.offsets[0]) if len(parents) else 0
    deltas = sum(int(weights[i, p]) for i,p in enumerate(parents) if p >= 0)
    # uint32 symmetric-difference row IDs; uint32 offsets and int32 parents;
    # metadata and missing postings are shared with the original color index.
    shared = sum(a.nbytes for name,a in index.arrays().items() if name not in ('postings','posting_offsets'))
    compressed = shared + 4*(root+deltas) + 4*(len(parents)+1) + parents.nbytes
    color = sum(a.nbytes for a in index.arrays().values())
    return {'classes':len(parents),'root_ids':root,'delta_ids':deltas,'original_bytes':color,
            'estimated_mst_bytes':compressed,'estimated_savings_fraction':1-compressed/color if color else 0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); guard()
    if args.output.exists(): raise FileExistsError(args.output)
    verified=json.loads((args.workload/'verified.json').read_text())
    if sha(args.workload/'workload.npz')!=verified['workload_sha256']:
        raise ValueError('workload mismatch')
    results={}
    for n in SIZES:
        start=time.perf_counter(); ref,_,counts=load(args.workload,n)
        results[n]=feasibility(InvertedIndex(ref,counts,colors=True))
        results[n]['seconds']=time.perf_counter()-start
        print(n,results[n],flush=True)
    with args.output.open('x') as f: json.dump({'sizes':results,'workload_sha256':verified['workload_sha256']},f,indent=2)


if __name__=='__main__': main()
