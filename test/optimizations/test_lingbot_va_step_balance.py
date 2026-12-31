# SPDX-License-Identifier: BSD-3-Clause
import os

import pytest
from torch.utils.data import DataLoader, DistributedSampler

from turbo_physai.optimizations.models.lingbot_va.sampling import (
    LengthBalancedSampler, persistent_loader,
)
from turbo_physai.optimizations.models.lingbot_va.step_balance import sparse_blocks


@pytest.mark.parametrize("frames,chunk,window,expected", [
    (97, 4, 37, (558, 371)),
    (114, 4, 62, (866, 423)),
    (72, 2, 64, (322, 193)),
])
def test_libero_trace_blocks(frames, chunk, window, expected):
    assert sparse_blocks(frames, chunk, window) == expected


@pytest.mark.parametrize("size", [3, 80, 103, 500])
def test_preserve_microbatch_membership(size):
    lengths = [128 + (i * 37) % 350 for i in range(size)]
    baseline, optimized = [], []
    for rank in range(8):
        src = DistributedSampler(lengths, 8, rank, seed=42)
        old = LengthBalancedSampler(src, lengths, 10)
        new = LengthBalancedSampler(src, lengths, 10, balance_work=True)
        for epoch in [2, 0, 1]:
            src.set_epoch(epoch)
            baseline.append(list(old))
            optimized.append(list(new))
            assert list(new) == optimized[-1]
    for e in range(3):
        before = list(zip(*baseline[e::3]))
        after = list(zip(*optimized[e::3]))
        assert list(map(sorted, before)) == list(map(sorted, after))
        if size >= 80:
            assert before != after


class Samples:
    def __len__(self):
        return 16

    def __getitem__(self, i):
        return os.getpid(), i


@pytest.mark.parametrize("workers", [0, 1])
def test_worker_reuse_and_epoch(workers):
    dataset = Samples()
    source = DistributedSampler(dataset, 8, 0, seed=42)
    original = DataLoader(dataset, sampler=source, num_workers=workers)
    loader = persistent_loader(original)
    assert loader.sampler is source
    assert loader.persistent_workers == bool(workers)
    assert persistent_loader(loader) is loader
    pids = set()
    for epoch in range(2):
        source.set_epoch(epoch)
        batches = list(loader)
        assert [int(i) for _, i in batches] == list(source)
        pids.update(int(pid) for pid, _ in batches)
    assert len(pids) == 1


def test_preserve_initial_static_shape():
    lengths = [128 + (i * 37) % 350 for i in range(500)]
    for rank in range(8):
        src = DistributedSampler(lengths, 8, rank, seed=42)
        old = LengthBalancedSampler(src, lengths, 10)
        new = LengthBalancedSampler(src, lengths, 10, balance_work=True)
        assert next(iter(old)) == next(iter(new))


def _enable_joint(monkeypatch):
    monkeypatch.setenv("LINGBOT_GEMM_PROFILE", "gfx936-54b2dd1c")
    monkeypatch.setenv("HIPBLASLT_TUNING_OVERRIDE_FILE", "/test/gfx936-54b2dd1c.csv")
    monkeypatch.delenv("LINGBOT_JOINT_BALANCE", raising=False)


def test_profile_gates(monkeypatch):
    from turbo_physai.optimizations.models.lingbot_va.step_balance import _tuned_profile

    _enable_joint(monkeypatch)
    assert _tuned_profile()
    monkeypatch.setenv("LINGBOT_JOINT_BALANCE", "0")
    assert not _tuned_profile()
    monkeypatch.setenv("LINGBOT_JOINT_BALANCE", "1")
    monkeypatch.setenv("HIPBLASLT_TUNING_OVERRIDE_FILE", "/tmp/other.csv")
    assert not _tuned_profile()
    monkeypatch.delenv("HIPBLASLT_TUNING_OVERRIDE_FILE")
    assert not _tuned_profile()


def test_calibrated_flex_and_last_micro():
    from turbo_physai.optimizations.models.lingbot_va.step_balance import tuned_work

    total, flex = tuned_work(456, 4, 62)
    last, forward = tuned_work(456, 4, 62, True)
    assert flex == pytest.approx(0.462 * 866 + 0.761 * 423)
    assert forward == pytest.approx(0.087 * 866 + 0.147 * 423)
    assert total - flex == pytest.approx(0.155 * 8320)
    assert last - forward == pytest.approx(0.3 * (total - flex))
    assert 0 < forward < flex and 0 < last < total


@pytest.mark.parametrize("size", [80, 103, 500])
def test_joint_windows(monkeypatch, size):
    import random
    import torch

    _enable_joint(monkeypatch)
    lengths = [128 + (i * 37) % 350 for i in range(size)]
    def collect(mode):
        monkeypatch.setenv("LINGBOT_JOINT_BALANCE", mode)
        ranks = []
        for r in range(8):
            source = DistributedSampler(lengths, 8, r, seed=42)
            sampler = LengthBalancedSampler(source, lengths, 10, balance_work=True)
            indices = []
            for epoch in range(3):
                source.set_epoch(epoch)
                indices.extend(sampler)
            ranks.append(indices)
        return list(zip(*ranks))

    state = random.getstate(), torch.get_rng_state()
    before = collect("0")
    after = collect("1")
    assert before[0] == after[0]
    assert list(map(sorted, before)) == list(map(sorted, after))
    assert after != before and after == collect("1")
    assert random.getstate() == state[0]
    assert torch.equal(torch.get_rng_state(), state[1])


def test_refine_preserves_rows_and_peak():
    from turbo_physai.optimizations.models.lingbot_va.step_balance import _refine

    order = [[0, 1], [0, 1]]
    loads = [8., 8.]
    _refine(order, [[4., 4.], [4., 4.]], [[1., 3.], [1., 3.]], loads)
    assert order == [[1, 0], [0, 1]]
    assert loads == [8., 8.]
