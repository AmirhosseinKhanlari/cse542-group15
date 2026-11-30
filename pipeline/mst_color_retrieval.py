"""Prototype exact MST-compressed color postings, reconstructed one list at a time."""
from dataclasses import dataclass
import time

import numpy as np

from experiments.mst_feasibility import tree
from pipeline.flow_retrieval import InvertedIndex, _best, _flatten, _matrix


@dataclass
class ReconstructionWork:
    lists: int = 0
    edges: int = 0
    seconds: float = 0.0


class MSTColorIndex:
    """One root plus symmetric-difference posting IDs along a minimum spanning tree.

    Temporary query scratch includes one reference-sized bit vector and one materialized
    posting list. No reconstructed color lists persist between lookups or queries.
    """
    def __init__(self, reference, bin_counts):
        base = InvertedIndex(reference, bin_counts, colors=True)
        self.rows = base.rows
        self.feature_offsets = base.feature_offsets
        self.token_to_color = base.token_to_color
        self.missing, self.missing_offsets = base.missing, base.missing_offsets
        self.parents, _ = tree(base)
        def posting(i):
            a,b=base.offsets[i:i+2]
            return base.values[a:b]
        deltas = [posting(i).copy() if parent < 0 else
                  np.setxor1d(posting(i), posting(parent), assume_unique=True).astype('<u4')
                  for i,parent in enumerate(self.parents)]
        self.deltas, self.offsets = _flatten(deltas)

    def arrays(self):
        a={'row_count':np.asarray(self.rows,dtype='<u4'), 'feature_offsets':self.feature_offsets,
           'token_to_color':self.token_to_color, 'parents':self.parents,
           'delta_offsets':self.offsets, 'delta_ids':self.deltas}
        if self.missing.size: a.update(missing=self.missing,missing_offsets=self.missing_offsets)
        return a

    def reconstruct(self, color, mask=None):
        if not 0 <= color < len(self.parents): raise ValueError('unknown color')
        if mask is None: mask=np.zeros(self.rows,bool)
        else: mask.fill(False)
        node=int(color); depth=0
        while node >= 0:
            a,b=self.offsets[node:node+2]
            mask[self.deltas[a:b]] ^= True
            node=int(self.parents[node]); depth+=1
            if depth > len(self.parents): raise ValueError('cyclic parent tree')
        return np.flatnonzero(mask), depth

    def score(self, queries, work=None):
        q=_matrix(queries,len(self.feature_offsets)-1); widths=np.diff(self.feature_offsets)
        output=np.full(len(q),np.nan)
        if not self.rows: return output
        acc=np.empty(self.rows,np.uint16); mask=np.zeros(self.rows,bool)
        for i, query in enumerate(q):
            nvalid=int((query>=0).sum())
            if not nvalid: continue
            keep=(query>=0)&(query<widths)
            tokens=self.feature_offsets[:-1][keep]+query[keep].astype(np.uint32)
            colors=self.token_to_color[tokens]
            colors=colors[colors!=np.iinfo(np.uint32).max]
            multiplicity=np.bincount(colors,minlength=len(self.parents)); colors=np.flatnonzero(multiplicity)
            acc.fill(0)
            for color in colors:
                start=time.perf_counter() if work is not None else None
                ids,depth=self.reconstruct(color,mask)
                if work is not None:
                    work.seconds+=time.perf_counter()-start; work.lists+=1; work.edges+=depth
                acc[ids]+=multiplicity[color]
            if not self.missing.size:
                output[i]=acc.max()/nvalid
            else:
                denominator=np.full(self.rows,nvalid,np.uint16)
                for f in np.flatnonzero(query>=0):
                    a,b=self.missing_offsets[f:f+2]
                    if a != b: denominator[self.missing[a:b]]-=1
                score=_best(acc,denominator)
                output[i]=score if np.isfinite(score) else np.nan
        return output
