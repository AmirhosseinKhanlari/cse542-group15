"""Bounded CSR construction for conventional and color-class inverted indexes."""
import numpy as np

from pipeline.flow_retrieval import InvertedIndex
from pipeline.partition_refinement import summarize_partition


_UINT32_MAX = np.iinfo(np.uint32).max
_SENTINEL = np.uint32(_UINT32_MAX)


def _counts(bin_counts):
    counts = np.asarray(bin_counts)
    if (counts.ndim != 1 or not 0 < len(counts) <= np.iinfo(np.uint16).max
            or counts.dtype.kind not in 'iu' or (counts <= 0).any()
            or int(counts.max()) > np.iinfo(np.int16).max):
        raise ValueError('invalid feature bin counts')
    result = counts.astype(np.uint32)
    if int(np.sum(result, dtype=np.uint64)) > _UINT32_MAX:
        raise ValueError('vocabulary offset overflow')
    return result


def _validate(reference, counts, build_chunk):
    ref = np.asarray(reference)
    if (ref.ndim != 2 or ref.shape[1] != len(counts) or ref.dtype.kind not in 'iu'
            or ref.size >= _UINT32_MAX):
        raise ValueError('expected a fixed-width integer bin matrix')
    for start in range(0, len(ref), build_chunk):
        part = ref[start:start + build_chunk]
        if (part < -1).any() or (part >= counts).any():
            raise ValueError('reference bins or missing marker out of range')
    return ref


def _count_present(ref, feature_offsets, build_chunk):
    widths = np.diff(feature_offsets).astype(np.int64)
    counts = np.zeros(int(feature_offsets[-1]), dtype=np.uint64)
    for start in range(0, len(ref), build_chunk):
        part = ref[start:start + build_chunk]
        for f, width in enumerate(widths):
            values = part[:, f]
            valid = values >= 0
            if not bool(valid.any()):
                continue
            base = int(feature_offsets[f])
            counts[base:base + width] += np.bincount(values[valid], minlength=width).astype(np.uint64)
    return counts.astype(np.uint32)


def _count_missing(ref, build_chunk):
    counts = np.zeros(ref.shape[1], dtype=np.uint64)
    for start in range(0, len(ref), build_chunk):
        part = ref[start:start + build_chunk]
        for f in range(ref.shape[1]):
            counts[f] += np.count_nonzero(part[:, f] == -1)
    return counts


def _offsets(counts):
    total = int(np.sum(counts, dtype=np.uint64))
    if total > _UINT32_MAX:
        raise ValueError('CSR posting offset overflow')
    offsets = np.empty(len(counts) + 1, dtype='<u4')
    offsets[0] = 0
    np.cumsum(np.asarray(counts, dtype=np.uint32), dtype=np.uint32, out=offsets[1:])
    return offsets, total


def _representatives(token_class, token_count):
    n_colors = 0
    for cls in token_class:
        if cls != _SENTINEL and int(cls) >= n_colors:
            n_colors = int(cls) + 1
    representatives = np.full(n_colors, -1, dtype=np.int64)
    for token in range(len(token_class)):
        cls = token_class[token]
        if cls == _SENTINEL or token_count[token] == 0:
            continue
        color = int(cls)
        if representatives[color] < 0:
            representatives[color] = token
    if bool((representatives < 0).any()):
        raise ValueError('missing color representative')
    return representatives


def _fill(values, offsets, ref, feature_offsets, build_chunk, representatives=None):
    widths = np.diff(feature_offsets).astype(np.int64)
    cursors = offsets[:-1].astype(np.int64)
    allowed = None
    if representatives is not None:
        allowed = np.full(int(feature_offsets[-1]), _UINT32_MAX, dtype=np.uint32)
        for color, token in enumerate(representatives):
            allowed[token] = np.uint32(color)
    for start in range(0, len(ref), build_chunk):
        part = ref[start:start + build_chunk]
        for f, width in enumerate(widths):
            values_col = part[:, f]
            base = int(feature_offsets[f])
            for b in range(width):
                token = base + b
                if allowed is not None and allowed[token] == _SENTINEL:
                    continue
                rows = np.flatnonzero(values_col == b)
                if not rows.size:
                    continue
                color = int(allowed[token]) if allowed is not None else token
                begin = cursors[color]
                values[begin:begin + rows.size] = (start + rows).astype('<u4')
                cursors[color] = begin + rows.size


def _fill_missing(values, offsets, ref, build_chunk):
    cursors = offsets[:-1].astype(np.int64)
    for start in range(0, len(ref), build_chunk):
        part = ref[start:start + build_chunk]
        for f in range(ref.shape[1]):
            rows = np.flatnonzero(part[:, f] == -1)
            if not rows.size:
                continue
            begin = cursors[f]
            values[begin:begin + rows.size] = (start + rows).astype('<u4')
            cursors[f] = begin + rows.size


class BoundedInvertedIndex(InvertedIndex):
    """Bounded construction with the exact layout and query behavior of InvertedIndex."""
    def __init__(self, reference, bin_counts, *, colors=False, build_chunk=4096, strategy='word'):
        build_chunk = int(build_chunk)
        if build_chunk < 1:
            raise ValueError('build_chunk must be positive')
        if colors and strategy not in ('word', 'direct'):
            raise ValueError('strategy must be word or direct')
        counts = _counts(bin_counts)
        ref = _validate(reference, counts, build_chunk)
        feature_offsets = np.r_[np.uint32(0), np.cumsum(counts, dtype=np.uint32)]
        self.rows = len(ref)
        self.feature_offsets = feature_offsets
        self.build_chunk = build_chunk
        self.strategy = strategy if colors else None

        if colors:
            summary = summarize_partition(ref, feature_offsets, strategy)
            self.token_to_color = np.asarray(summary.token_class, dtype='<u4')
            representatives = _representatives(self.token_to_color, summary.token_count)
            present_count = summary.token_count[representatives]
        else:
            self.token_to_color = None
            representatives = None
            present_count = _count_present(ref, feature_offsets, build_chunk)
        self.offsets, present_total = _offsets(present_count)

        missing_count = _count_missing(ref, build_chunk)
        self.missing_offsets, missing_total = _offsets(missing_count)
        if present_total + missing_total > _UINT32_MAX:
            raise ValueError('combined posting offset overflow')

        self.values = np.empty(present_total, dtype='<u4')
        _fill(self.values, self.offsets, ref, feature_offsets, build_chunk, representatives)
        self.missing = np.empty(missing_total, dtype='<u4')
        _fill_missing(self.missing, self.missing_offsets, ref, build_chunk)

        n_tokens = int(feature_offsets[-1])
        chunk_scratch = build_chunk * (1 + np.dtype(ref.dtype).itemsize + np.dtype(np.intp).itemsize)
        refinement = 0
        if colors:
            allowed = n_tokens * np.dtype(np.uint32).itemsize
            refinement = (n_tokens * 52 if strategy == 'word' else n_tokens * 40) + allowed + 512
        self._scratch_bytes = max(chunk_scratch, refinement)

    def scratch_bytes(self):
        """Conservative estimate of peak construction scratch, excluding persistent arrays."""
        return self._scratch_bytes
