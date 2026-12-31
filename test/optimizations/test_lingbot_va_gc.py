# SPDX-License-Identifier: BSD-3-Clause
"""Check training GC scope, reporting and DataLoader initialization."""

import gc
from types import SimpleNamespace

import pytest

from turbo_physai.optimizations.common.gc_control import training_gc


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("disable,timing", [(True, True), (False, True), (True, False)])
def test_gc_scope(enabled, disable, timing, capsys):
    prior = gc.isenabled()
    callbacks = list(gc.callbacks)
    calls = []
    init = calls.append
    loader = SimpleNamespace(worker_init_fn=init)
    trainer = SimpleNamespace(config=SimpleNamespace(rank=3, gc_interval=50),
                              train_loader=loader, step=50)
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(RuntimeError, match="training failed"):
            with training_gc(loader, rank=3, current_step=lambda: trainer.step, disable=disable, timing=timing):
                assert gc.isenabled() == (enabled and not disable)
                gc.collect()
                assert gc.isenabled() == (enabled and not disable)
                raise RuntimeError("training failed")
        assert gc.isenabled() == enabled
        assert loader.worker_init_fn is init
        assert gc.callbacks == callbacks
        output = capsys.readouterr().out
        assert ("rank=3 step=50 gen=2" in output) == timing
        assert ("total_ms=" in output) == timing
        if disable:
            with training_gc(loader, rank=3, current_step=lambda: trainer.step):
                loader.worker_init_fn(9)
                assert gc.isenabled() == enabled
            assert calls == [9]
    finally:
        (gc.enable if prior else gc.disable)()
