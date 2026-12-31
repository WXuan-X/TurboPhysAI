# SPDX-License-Identifier: BSD-3-Clause
"""Check training GC scope and DataLoader initialization."""

import gc
from types import SimpleNamespace

import pytest

from turbo_physai.optimizations.common.gc_control import training_gc


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("failure", [False, True])
def test_gc_scope(enabled, failure, capsys):
    prior = gc.isenabled()
    callbacks = list(gc.callbacks)
    calls = []
    init = calls.append
    loader = SimpleNamespace(worker_init_fn=init)

    def train():
        with training_gc(loader):
            assert not gc.isenabled()
            assert gc.callbacks == callbacks
            gc.collect()
            assert not gc.isenabled()
            if failure:
                raise RuntimeError("training failed")

    try:
        (gc.enable if enabled else gc.disable)()
        if failure:
            with pytest.raises(RuntimeError, match="training failed"):
                train()
        else:
            train()
        assert gc.isenabled() == enabled
        assert loader.worker_init_fn is init
        assert gc.callbacks == callbacks
        assert not capsys.readouterr().out
        with training_gc(loader):
            loader.worker_init_fn(9)
            assert gc.isenabled() == enabled
        assert calls == [9]
    finally:
        (gc.enable if prior else gc.disable)()
