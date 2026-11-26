"""Exact partition-refinement summaries for color-class postings."""
from dataclasses import dataclass

import numpy as np


_UINT32_MAX = np.iinfo(np.uint32).max
_SENTINEL = np.uint32(_UINT32_MAX)
_U64 = np.uint64


@dataclass
class PartitionSummary:
    token_class: np.ndarray
    token_count: np.ndarray


def _layout(feature_offsets):
    offsets = np.asarray(feature_offsets)
    widths = np.diff(offsets).astype(np.int64)
    return offsets, widths, int(offsets[-1])


def _popcount_u64(values):
    x = values - ((values >> _U64(1)) & _U64(0x5555555555555555))
    x = (x & _U64(0x3333333333333333)) + ((x >> _U64(2)) & _U64(0x3333333333333333))
    x = (x + (x >> _U64(4))) & _U64(0x0F0F0F0F0F0F0F0F)
    return (x * _U64(0x0101010101010101)) >> _U64(56)


def canonical_summary(token_class, token_count):
    """Assign canonical nonempty class IDs by first token order; empty tokens get the sentinel."""
    token_class = np.asarray(token_class)
    count = np.asarray(token_count, dtype=np.uint32)
    classes = np.full(len(count), _SENTINEL, dtype='<u4')
    seen = {}
    next_id = 0
    for t in range(len(count)):
        if count[t] == 0:
            continue
        source = int(token_class[t])
        label = seen.get(source)
        if label is None:
            label = next_id
            seen[source] = label
            next_id += 1
        classes[t] = np.uint32(label)
    return PartitionSummary(classes, count)


def refine_partition_direct(reference, feature_offsets):
    """One-flow refinement with separate count, split, reassign and reset passes."""
    offsets, widths, n_tokens = _layout(feature_offsets)
    rows, features = reference.shape
    token_class = np.zeros(n_tokens, dtype=np.uint32)
    class_size = np.empty(max(n_tokens, 1), dtype=np.uint32)
    class_size[0] = np.uint32(n_tokens)
    token_count = np.zeros(n_tokens, dtype=np.uint32)
    present_count = np.zeros(n_tokens, dtype=np.uint32)
    touched = np.empty(n_tokens, dtype=np.uint32)
    split_new = np.full(n_tokens, _SENTINEL, dtype=np.uint32)
    present_tokens = np.empty(features, dtype=np.uint32)
    next_class = 1

    for row in reference:
        present_len = 0
        for f, width in enumerate(widths):
            value = int(row[f])
            if value >= 0:
                present_tokens[present_len] = np.uint32(int(offsets[f]) + value)
                present_len += 1

        touched_len = 0
        for idx in range(present_len):
            token = int(present_tokens[idx])
            token_count[token] += np.uint32(1)
            cls = int(token_class[token])
            if present_count[cls] == 0:
                touched[touched_len] = np.uint32(cls)
                touched_len += 1
            present_count[cls] += np.uint32(1)

        for idx in range(touched_len):
            cls = int(touched[idx])
            present = present_count[cls]
            if present < class_size[cls]:
                if next_class >= n_tokens:
                    raise ValueError('partition class overflow')
                new = next_class
                next_class += 1
                split_new[cls] = np.uint32(new)
                class_size[new] = present
                class_size[cls] = class_size[cls] - present

        for idx in range(present_len):
            token = int(present_tokens[idx])
            cls = int(token_class[token])
            new = split_new[cls]
            if new != _SENTINEL:
                token_class[token] = new

        for idx in range(touched_len):
            cls = int(touched[idx])
            present_count[cls] = 0
            split_new[cls] = _SENTINEL

    return canonical_summary(token_class, token_count)


def refine_partition_word(reference, feature_offsets, word_bits=64):
    """Block-parallel refinement over exact 64-bit membership masks and prior class pairs."""
    if not 1 <= int(word_bits) <= 64:
        raise ValueError('word_bits must be between 1 and 64')
    word_bits = int(word_bits)
    offsets, widths, n_tokens = _layout(feature_offsets)
    rows = len(reference)
    token_class = np.zeros(n_tokens, dtype=np.uint32)
    class_size = np.empty(max(n_tokens, 1), dtype=np.uint32)
    class_size[0] = np.uint32(n_tokens)
    token_count = np.zeros(n_tokens, dtype=np.uint32)
    masks = np.zeros(n_tokens, dtype=np.uint64)
    pair_class = np.empty(n_tokens, dtype=np.uint32)
    pair_mask = np.empty(n_tokens, dtype=np.uint64)
    order = np.empty(n_tokens, dtype=np.intp)
    bit_values = (np.uint64(1) << np.arange(word_bits, dtype=np.uint64))
    next_class = 1

    for start in range(0, rows, word_bits):
        end = min(start + word_bits, rows)
        masks.fill(0)
        for f, width in enumerate(widths):
            values = reference[start:end, f]
            base = int(offsets[f])
            for b in range(width):
                present = np.flatnonzero(values == b)
                if present.size:
                    masks[base + b] = np.bitwise_or.reduce(bit_values[present])

        token_count += _popcount_u64(masks).astype(np.uint32)
        pair_class[:] = token_class
        pair_mask[:] = masks
        order[:] = np.lexsort((pair_mask, pair_class))

        i = 0
        while i < n_tokens:
            cls = int(pair_class[order[i]])
            groups = []
            k = i
            while k < n_tokens and int(pair_class[order[k]]) == cls:
                mask = pair_mask[order[k]]
                stop = k + 1
                while stop < n_tokens and int(pair_class[order[stop]]) == cls \
                        and pair_mask[order[stop]] == mask:
                    stop += 1
                groups.append((k, stop, mask))
                k = stop
            if len(groups) > 1:
                base_group = 0
                for idx, (_, _, mask) in enumerate(groups):
                    if mask == np.uint64(0):
                        base_group = idx
                        break
                for idx, (begin, stop, _) in enumerate(groups):
                    if idx == base_group:
                        class_size[cls] = np.uint32(stop - begin)
                        continue
                    if next_class >= n_tokens:
                        raise ValueError('partition class overflow')
                    new = next_class
                    next_class += 1
                    token_class[order[begin:stop]] = np.uint32(new)
                    class_size[new] = np.uint32(stop - begin)
            i = k

    return canonical_summary(token_class, token_count)


def summarize_partition(reference, feature_offsets, strategy='word'):
    if strategy == 'word':
        return refine_partition_word(reference, feature_offsets)
    if strategy == 'direct':
        return refine_partition_direct(reference, feature_offsets)
    raise ValueError(f'unknown refinement strategy: {strategy}')


def merge_summaries(left, right):
    """Merge exact pairs of local class IDs; occurrence counts add elementwise."""
    if len(left.token_class) != len(right.token_class) or len(left.token_count) != len(right.token_count):
        raise ValueError('partition summaries have different vocabulary sizes')
    left_count = left.token_count.astype(np.uint64)
    right_count = right.token_count.astype(np.uint64)
    if bool((_UINT32_MAX - left_count < right_count).any()):
        raise ValueError('partition occurrence-count overflow')
    count = (left_count + right_count).astype(np.uint32)
    classes = np.full(len(count), _SENTINEL, dtype='<u4')
    mapping = {}
    next_id = 0
    for t in range(len(count)):
        if count[t] == 0:
            continue
        key = (int(left.token_class[t]), int(right.token_class[t]))
        label = mapping.get(key)
        if label is None:
            label = next_id
            mapping[key] = label
            next_id += 1
        classes[t] = np.uint32(label)
    return PartitionSummary(classes, count)
