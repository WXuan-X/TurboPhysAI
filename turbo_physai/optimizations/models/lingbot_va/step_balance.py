# SPDX-License-Identifier: BSD-3-Clause
"""Rank assignment for LIBERO, with gradients synchronized once per window."""

import os
from functools import lru_cache, reduce
from operator import or_

from .mask_sync import mask_sizes


def _unions(bits):
    prefix = [0]
    suffix = [0] * (len(bits) + 1)
    for v in bits:
        prefix.append(prefix[-1] | v)
    for i in reversed(range(len(bits))):
        suffix[i] = suffix[i + 1] | bits[i]
    return prefix, suffix


@lru_cache(maxsize=512)
def _layout(frames, chunk):
    # For each (noise, frame ID) keep a bitset of the tiles it touches.
    positions = {}
    start = 0
    for kind, tokens in ((0, 32), (1, 4)):
        for clean in (False, True):
            for first in range(0, frames, chunk):
                end = start + min(chunk, frames - first) * tokens
                key = (clean, (first // chunk) * 2 + kind)
                positions[key] = (1 << ((end + 127) // 128)) - (1 << (start // 128))
                start = end

    count = (start + 127) // 128
    padding = (1 << (count - 1)) if start % 128 else 0
    steps = len(positions) // 2
    clean = [positions[True, i] for i in range(steps)]
    noisy = [positions[False, i] for i in range(steps)]
    return count, padding, clean, noisy, _unions(clean), _unions(noisy)


@lru_cache(maxsize=32768)
def sparse_blocks(frames, chunk, window):
    """Count full and partial 128x128 blocks without materializing an SxS mask."""
    count, padding, clean, noisy, (cp, cs), (np, ns) = _layout(frames, chunk)
    any_keys = [0] * count
    all_keys = [(1 << count) - 1] * count
    if padding:
        all_keys[-1] = 0
    # A tile can contain both visible and hidden tokens. Accumulate both
    # explicitly to distinguish partial tiles from fully visible tiles.
    for t in range(len(clean)):
        lo = max(0, t - window)
        history = reduce(or_, clean[lo:t], 0)
        hidden = padding | cp[lo]
        pairs = ((clean[t], history | clean[t], hidden | cs[t + 1] | np[-1]),
                 (noisy[t], history | noisy[t], hidden | cs[t] | np[t] | ns[t + 1]))
        for queries, visible, excluded in pairs:
            while queries:
                bit = queries & -queries
                row = bit.bit_length() - 1
                any_keys[row] |= visible
                all_keys[row] &= ~excluded
                queries ^= bit
    full = sum(v.bit_count() for v in all_keys)
    return full, sum(v.bit_count() for v in any_keys) - full


def estimated_work(length, chunk, window):
    """Relative cost fitted to gfx936 BF16, 24 heads and FFN width 14336."""
    frames = (length + 3) // 4
    tokens = ((frames * 72 + 127) // 128) * 128
    full, partial = sparse_blocks(frames, chunk, window)
    # Shorter sequences expose more host submission time. Separate the two
    # measured AddMM slow regions (N=3072 and N=14336 with K=3072).
    base = 0.132 * tokens + 0.081 * max(4096 - tokens, 0)
    penalty = 260 * (7936 <= tokens <= 8448) + 190 * (7680 <= tokens <= 8704)
    return base + 0.55 * full + 0.62 * partial + penalty


def _tuned_profile():
    # The launcher validates the GPU, library, database and override file
    # before torchrun. Never probe rank-local hardware for sampler decisions.
    return (os.environ.get("LINGBOT_GEMM_PROFILE") == "gfx936-54b2dd1c"
            and os.environ.get("LINGBOT_JOINT_BALANCE", "1") == "1"
            and os.environ.get("HIPBLASLT_TUNING_OVERRIDE_FILE", "").endswith(
                "/gfx936-54b2dd1c.csv"))


def tuned_work(length, chunk, window, forward_only=False):
    """Return total and FlexAttention costs before the first reduce-scatter."""
    frames = (length + 3) // 4
    tokens = ((frames * 72 + 127) // 128) * 128
    full, partial = sparse_blocks(frames, chunk, window)
    # gfx936, BF16, 30 layers. The two tuned AddMM regions now follow
    # the normal token cost. Fit the remaining work after subtracting the
    # measured savings. Constants shared by all ranks cancel within a row.
    base = 0.155 * tokens + 0.070 * max(5120 - tokens, 0)
    if forward_only:
        # Last microbatch: no checkpoint recompute or backward before RS.
        flex = 0.087 * full + 0.147 * partial
        return 0.30 * base + flex, flex
    flex = 0.462 * full + 0.761 * partial
    return base + flex, flex


def _refine(assignment, costs, attention, loads):
    """Bounded within-row swaps to balance total and attention work together."""
    ranks = range(len(loads))
    flex = [sum(attention[j][row[r]] for j, row in enumerate(assignment)) for r in ranks]
    # Two passes keep CPU overhead bounded. Never increase the predicted
    # slowest rank. Flex is a secondary objective (half weight before squaring).
    ceiling = max(loads)
    for _ in range(2):
        changed = False
        for row, total, attn in zip(assignment, costs, attention):
            for a in ranks:
                for b in range(a):
                    x, y = row[a], row[b]
                    dt = total[y] - total[x]
                    if loads[a] + dt > ceiling or loads[b] - dt > ceiling:
                        continue
                    df = attn[y] - attn[x]
                    # Half the change in the sum of squared deviations.
                    score = dt * (loads[a] - loads[b] + dt)
                    score += 0.25 * df * (flex[a] - flex[b] + df)
                    if score < -1e-8:
                        row[a], row[b] = y, x
                        loads[a] += dt
                        loads[b] -= dt
                        flex[a] += df
                        flex[b] -= df
                        changed = True
        if not changed:
            break


def balance_rows(rows, lengths, seed, first, accumulation):
    """Reassign ranks within each microbatch, never change its sample set."""
    if len(rows) < 2:
        return rows
    world = len(rows[0])
    tuned = _tuned_profile()
    costs, attention = [], []
    for j, row in enumerate(rows):
        step, micro = divmod(first + j, accumulation)
        chunk, window = mask_sizes(seed, step, accumulation, micro)
        # Only the forward portion of the last microbatch precedes the
        # first reduce-scatter; the rest runs in lockstep across ranks.
        last = micro == accumulation - 1
        if tuned:
            pairs = [tuned_work(lengths[i], chunk, window, last) for i in row]
            total, flex = zip(*pairs)
            costs.append(total)
            attention.append(flex)
        else:
            scale = 0.3 if last else 1.0
            costs.append([estimated_work(lengths[i], chunk, window) * scale for i in row])

    loads = [0.0] * world
    assignment = [[None] * world for _ in rows]
    order = sorted(range(len(rows)), key=lambda j: max(costs[j]) - min(costs[j]), reverse=True)
    for j in order:
        # Pair the heaviest remaining samples with the least loaded ranks.
        targets = sorted(range(world), key=lambda r: (loads[r], (r - first // accumulation) % world))
        sources = sorted(range(world), key=costs[j].__getitem__, reverse=True)
        for rank, src in zip(targets, sources):
            assignment[j][rank] = src
            loads[rank] += costs[j][src]
    if tuned:
        _refine(assignment, costs, attention, loads)
    original = list(map(sum, zip(*costs)))
    if max(loads) >= max(original):
        return rows
    out = [[row[i] for i in order] for row, order in zip(rows, assignment)]
    if first == 0:
        # Preserve the first static shape in each rank's Inductor cache by
        # permuting whole columns. Sorted pairs also handle padded duplicates.
        columns = [0] * world
        old_order = sorted(range(world), key=rows[0].__getitem__)
        new_order = sorted(range(world), key=out[0].__getitem__)
        for rank, src in zip(old_order, new_order):
            columns[rank] = src
        return [[row[src] for src in columns] for row in out]
    return out
