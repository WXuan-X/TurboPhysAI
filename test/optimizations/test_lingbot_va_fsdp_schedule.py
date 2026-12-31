# SPDX-License-Identifier: BSD-3-Clause
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from turbo_physai.optimizations.common.distributed.fsdp import (
    retain_during_accumulation,
    set_forward_prefetch_order,
)
from turbo_physai.optimizations.models.lingbot_va import fsdp


class Module:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.targets = None

    def set_modules_to_forward_prefetch(self, targets):
        self.targets = targets


@pytest.mark.parametrize("depth", [0, 1, 2, 3, 30])
def test_forward_order(depth):
    modules = [Module() for _ in range(13)]
    assert set_forward_prefetch_order(([m] for m in modules), depth)
    for i, module in enumerate(modules):
        expected = [target for j, target in enumerate(modules)
                    if depth and j > 0 and max(0, j - depth) == i]
        assert module.targets == expected


def test_model_order(monkeypatch):
    monkeypatch.setattr(fsdp, "fully_shard", Mock())
    blocks = [Module(attn1=Module(), attn2=Module(), ffn=Module()) for _ in range(2)]
    model = Module(blocks=blocks)
    fsdp.residency_factory(lambda: None, {})(model)
    assert model.targets is None
    fsdp.residency_factory(lambda: None, {"forward_prefetch_depth": 1})(model)
    a, b = blocks
    assert model.targets == [a, a.attn1, a.attn2, a.ffn]
    assert a.targets == [b, b.attn1, b.attn2, b.ffn]
    assert b.targets == []
    for block in blocks:
        for child in (block.attn1, block.attn2, block.ffn):
            assert child.targets is None


def test_schedule_rejects_unsupported_and_repeated_modules():
    m = Module()
    assert not set_forward_prefetch_order([[m], [object()]], 2)
    assert m.targets is None
    with pytest.raises(ValueError, match="repeated"):
        set_forward_prefetch_order([[m], [m]], 2)
    for bad in (True, 2.5, -1):
        with pytest.raises(ValueError):
            fsdp.residency_factory(lambda: None, {"forward_prefetch_depth": bad})


@pytest.mark.parametrize("steps", [1, 2, 10])
def test_restore_shards_for_optimizer(steps):
    setter = Mock()
    model = SimpleNamespace(set_reshard_after_backward=setter)
    with retain_during_accumulation(model, steps) as prepare:
        for _ in range(3):
            for i in range(steps):
                prepare(i)
                if setter.called:
                    assert setter.call_args == call(i == steps - 1, recurse=True)
    assert setter.call_count == (0 if steps == 1 else 6)


def test_reset_policy_on_error():
    setter = Mock()
    model = SimpleNamespace(set_reshard_after_backward=setter)
    with pytest.raises(ValueError):
        with retain_during_accumulation(model, 4) as prepare:
            prepare(0)
            prepare(4)
    assert setter.call_args_list == [call(False, recurse=True), call(True, recurse=True)]


def test_sac_ignores_only_profiler_scopes_and_restores_state():
    import torch
    from torch.utils import checkpoint

    ignored = getattr(checkpoint, "SAC_IGNORED_OPS", None)
    if not isinstance(ignored, set):
        pytest.skip("Installed PyTorch uses a different SAC API")
    initial = ignored.copy()
    model = SimpleNamespace(set_reshard_after_backward=Mock())
    annotations = {
        torch.ops.profiler._record_function_enter_new.default,
        torch.ops.profiler._record_function_exit._RecordFunction,
    }
    with pytest.raises(RuntimeError, match="stop"):
        with retain_during_accumulation(model, 2) as prepare:
            prepare(0)
            assert ignored == initial | annotations
            raise RuntimeError("stop")
    assert ignored == initial
