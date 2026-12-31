# SPDX-License-Identifier: BSD-3-Clause
import random

import pytest
import torch
from torch.utils.data import DistributedSampler

from turbo_physai.optimizations.models.lingbot_va.sampling import LengthBalancedSampler


def _schedule(lengths, steps, drop_last=False):
    orders = []
    for rank in range(8):
        src = DistributedSampler(lengths, 8, rank, seed=42, drop_last=drop_last)
        sampler = LengthBalancedSampler(src, lengths, 10, balance_work=True, total_steps=steps)
        epochs = {}
        for epoch in (2, 0, 1, 3, 4, 0):
            src.set_epoch(epoch)
            seq = list(sampler)
            assert len(seq) == len(src)
            assert len(sampler._plans) <= 3
            assert epochs.setdefault(epoch, seq) == seq
        orders.append([i for e in range(5) for i in epochs[e]])
    return list(zip(*orders)), len(src)


@pytest.mark.parametrize("size,steps,drop", [
    (500, 26, False), (500, 17, True), (160, 7, False),
    (81, 5, False), (11, 1, False), (80, 4, False),
])
def test_interstep_preserves_rows_epochs_and_training_prefix(monkeypatch, size, steps, drop):
    monkeypatch.setenv("LINGBOT_GEMM_PROFILE", "gfx936-54b2dd1c")
    monkeypatch.setenv("HIPBLASLT_TUNING_OVERRIDE_FILE", "/test/gfx936-54b2dd1c.csv")
    monkeypatch.delenv("LINGBOT_JOINT_BALANCE", raising=False)
    lengths = [128 + (i * 37) % 350 for i in range(size)]
    rng, state = random.getstate(), torch.get_rng_state()
    before, n = _schedule(lengths, None, drop)
    after, _ = _schedule(lengths, steps, drop)
    assert before[0] == after[0]
    assert rng == random.getstate() and torch.equal(state, torch.get_rng_state())

    def canonical(rows):
        return sorted(tuple(sorted(row)) for row in rows)
    for start in range(0, len(after), n):
        assert canonical(before[start:start+n]) == canonical(after[start:start+n])
    assert canonical(before[:steps*10]) == canonical(after[:steps*10])
    if size == 500:
        assert before[:steps*10] != after[:steps*10]
    if n < 10:
        assert before == after


def test_swap_reduces_step_gap_without_adding_work():
    from turbo_physai.optimizations.models.lingbot_va.interstep import row_work, spread_steps
    from turbo_physai.optimizations.models.lingbot_va.mask_sync import mask_sizes

    rows = [list(range(i, i+8)) for i in range(0, 160, 8)]
    lengths = [384] * 80 + [160] * 80
    def scores(schedule):
        return [sum(row_work(row, lengths, mask_sizes(42, step, 10, j), j == 9)
                    for j, row in enumerate(schedule[step*10:step*10+10]))
                for step in range(2)]

    before = scores(rows)
    changed = spread_steps(rows, lengths, 42, 0, 10)
    after = scores(changed)
    assert changed[0] == rows[0] and sorted(changed) == sorted(rows)
    assert max(after) < max(before)
    assert sum(after) <= sum(before)
    assert max(after) - min(after) < max(before) - min(before)


def test_cutoff_keeps_unconsumed_rows_out_of_the_prefix():
    lengths = [128 + (i * 37) % 350 for i in range(500)]
    src = DistributedSampler(lengths, 8, 0, seed=42)
    sampler = LengthBalancedSampler(src, lengths, 10, balance_work=True, total_steps=17)
    before = [row for _, rows in sampler._windows(2) for row in rows]
    after = [row for _, rows in sampler._plan(2) for row in rows]
    end = 17 * 10 - 2 * len(src)
    assert sorted(before[:end]) == sorted(after[:end])
    assert before[end:] == after[end:]
