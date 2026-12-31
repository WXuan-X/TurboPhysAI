# SPDX-License-Identifier: BSD-3-Clause
import random
from types import SimpleNamespace

import pytest

from turbo_physai.optimizations.models.lingbot_va.mask_sync import mask_sizes, synchronized_masks


class Trainer:
    gradient_accumulation_steps = 10
    train_loader = SimpleNamespace(sampler=SimpleNamespace(seed=42))

    def __init__(self, rank):
        self.config = SimpleNamespace(rank=rank)
        self.step = 0

    def _prepare_input_dict(self, batch_dict):
        return dict(batch_dict, chunk_size=self.config.rank, window_size=0)


def test_rank_and_resume_consistency(monkeypatch, capsys):
    monkeypatch.setenv("ENABLE_TORCH_PROFILER", "1")
    state = random.getstate()
    for rank in range(8):
        trainer = Trainer(rank)
        with synchronized_masks(trainer):
            for trainer.step in (4, 5):
                for micro in range(10):
                    data = trainer._prepare_input_dict({"sample": rank})
                    assert data["sample"] == rank
                    assert (data["chunk_size"], data["window_size"]) == mask_sizes(
                        42, trainer.step, 10, micro
                    )
        assert "_prepare_input_dict" not in vars(trainer)
    assert random.getstate() == state
    assert len({line.split("last=")[1] for line in capsys.readouterr().out.splitlines()}) == 1
    schedule = {mask_sizes(42, i, 10, j) for i in range(310) for j in range(10)}
    assert all(1 <= c <= 4 and 4 <= w <= 64 for c, w in schedule)
    assert len(schedule) > 200


def test_exception_restores_local_method():
    trainer = Trainer(0)
    original = trainer._prepare_input_dict = lambda batch: dict(batch)
    with pytest.raises(RuntimeError):
        with synchronized_masks(trainer):
            raise RuntimeError("aborted")
    assert trainer._prepare_input_dict is original


def test_rank_affinity_limits_helpers(monkeypatch):
    from turbo_physai.optimizations.models.lingbot_va import affinity

    changes = []
    monkeypatch.setattr(affinity.Path, "iterdir", lambda self: [SimpleNamespace(name="10")])
    monkeypatch.setattr(affinity.os, "sched_getaffinity", lambda tid: {103, 104, 105})
    monkeypatch.setattr(affinity.os, "sched_setaffinity", lambda tid, cpus: changes.append((tid, cpus)))
    env = {"TURBO_PHYSAI_RANK_AFFINITY": '{"6":"96-103,105-111"}', "LOCAL_RANK": "5"}
    affinity.apply_thread_affinity(environ=env)
    assert not changes
    env["LOCAL_RANK"] = "6"
    affinity.apply_thread_affinity(environ=env)
    assert changes == [(10, {103, 105})]
