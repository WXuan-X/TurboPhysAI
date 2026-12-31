# SPDX-License-Identifier: BSD-3-Clause
"""Balance optimizer-step cost by swapping complete rows within an epoch."""

from .mask_sync import mask_sizes
from .step_balance import tuned_work


def row_work(row, lengths, mask, last):
    """Full step includes the synchronized tail of the last backward pass."""
    costs = [tuned_work(lengths[i], *mask)[0] for i in row]
    mean = sum(costs) / len(costs)
    # During the final backward, faster ranks wait at reduce-scatter.
    return mean + (0.67 * (max(costs) - mean) if last else 0.0)


def spread_steps(rows, lengths, seed, first, accumulation, probes=8):
    """Return a permutation of rows, keeping each slot's original mask."""
    if not rows or first // accumulation == (first + len(rows) - 1) // accumulation:
        return rows

    result = list(rows)
    slots = {}
    masks = []
    last = []
    tokens = []
    for i, row in enumerate(result):
        step, micro = divmod(first + i, accumulation)
        slots.setdefault(step, []).append(i)
        masks.append(mask_sizes(seed, step, accumulation, micro))
        last.append(micro == accumulation - 1)
        tokens.append(sum(((lengths[n] + 3) // 4 * 72 + 127) // 128 * 128
                          for n in row) / len(row))

    def at(i, j):
        return row_work(result[j], lengths, masks[i], last[i])

    cost = [at(i, i) for i in range(len(rows))]
    target = sum(cost) / len(cost)
    # An epoch can start/end mid-step. Each fragment contributes its share
    # of the target; never pull samples across an epoch boundary.
    residual = {step: sum(cost[i] - target for i in indices)
                for step, indices in slots.items()}
    used = {0} if first == 0 else set()  # retain the initial static shape
    for _ in range(len(slots)):
        high = max(residual, key=residual.get)
        low = min(residual, key=residual.get)
        a, b = residual[high], residual[low]
        if a - b < 30:
            break
        # Shortlist by token gap, then evaluate BOTH destination masks
        # exactly. Only a bounded number of additional sparse masks is needed.
        pairs = [(abs(0.26 * (tokens[i] - tokens[j]) - (a - b) / 2), i, j)
                 for i in slots[high] if i not in used
                 for j in slots[low] if j not in used and tokens[i] > tokens[j]]
        best = None
        for _, i, j in sorted(pairs)[:probes]:
            x, y = at(i, j), at(j, i)
            da, db = x - cost[i], y - cost[j]
            # Don't flatten the profile by adding work to fast steps.
            if da + db > 0 or max(a + da, b + db) >= a:
                continue
            gain = a*a + b*b - (a + da)**2 - (b + db)**2
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, i, j, x, y, da, db)
        if best is None:
            break
        _, i, j, x, y, da, db = best
        residual[high] += da
        residual[low] += db
        result[i], result[j] = result[j], result[i]
        cost[i], cost[j] = x, y
        used.update((i, j))
    return result
