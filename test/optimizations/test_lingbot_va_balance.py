# SPDX-License-Identifier: BSD-3-Clause
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler

from turbo_physai.optimizations.models.lingbot_va import fsdp
from turbo_physai.optimizations.models.lingbot_va.sampling import install_length_balancing


class Videos:
    def __init__(self, n):
        metas = [dict(start_frame=10, end_frame=11+i) for i in range(n)]
        self._datasets = [SimpleNamespace(new_metas=metas[:3]), SimpleNamespace(new_metas=metas[3:])]
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


@pytest.mark.parametrize("size,drop_last", [(500, False), (103, True), (3, False)])
def test_global_steps(size, drop_last):
    dataset = Videos(size)
    baseline, balanced = [], []
    for rank in range(8):
        source = DistributedSampler(dataset, 8, rank, seed=42, drop_last=drop_last)
        loader = DataLoader(dataset, sampler=source, batch_size=1)
        install_length_balancing(loader, 10)
        before, after = [], []
        for epoch in range(3):
            loader.sampler.set_epoch(epoch)
            before.extend(source)
            state = torch.get_rng_state()
            order = list(loader.batch_sampler.sampler)
            assert torch.equal(state, torch.get_rng_state())
            assert order == [int(t.item()) for t in loader]
            after.extend(order)
        baseline.append(before)
        balanced.append(after)
    original, new = [list(zip(*v)) for v in (baseline, balanced)]
    assert len(original) == len(new) == len(source) * 3
    for start in range(0, len(new), 10):
        def samples(rows):
            return sorted(i for row in rows[start:start + 10] for i in row)
        assert samples(original) == samples(new)
    if size == 500:
        def spread(rows):
            return sum(max(row) - min(row) for row in rows)
        assert spread(new) < spread(original) / 2


def test_buffers(monkeypatch):
    monkeypatch.setattr(fsdp, "fully_shard", Mock())
    model = SimpleNamespace(blocks=[], set_reduce_scatter_max_input_buffers=Mock())
    key = "reduce_scatter_max_input_buffers"
    shard = fsdp.residency_factory(lambda: None, {key: 2})
    assert shard(model) is model
    model.set_reduce_scatter_max_input_buffers.assert_called_once_with(2, recurse=True)
    legacy = SimpleNamespace(blocks=[])
    assert shard(legacy) is legacy
    for value in (True, 0, -1, 1.5):
        with pytest.raises(ValueError):
            fsdp.residency_factory(lambda: None, {key: value})
