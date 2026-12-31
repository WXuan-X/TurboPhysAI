# SPDX-License-Identifier: BSD-3-Clause
"""Control cyclic GC only for the training process and report per-rank timings."""

import gc
import os
import time
from contextlib import contextmanager
from functools import partial


def _worker_init(worker_id, *, original, enabled):
    # Forked DataLoader workers otherwise inherit the trainer's GC policy.
    if enabled:
        gc.enable()
    if original is not None:
        original(worker_id)


@contextmanager
def training_gc(loader, *, rank, current_step, disable=True, timing=False):
    """Scope cyclic GC to a loop. The caller retains its manual GC cadence."""
    enabled = gc.isenabled()
    pid = os.getpid()
    init = loader.worker_init_fn
    started = 0
    count = 0
    total_ms = 0.0

    def observe(phase, info):
        nonlocal started, count, total_ms
        if os.getpid() != pid:
            return
        now = time.perf_counter_ns()
        if phase == "start":
            started = now
        elif started:
            elapsed = (now - started) / 1e6
            started = 0
            count += 1
            total_ms += elapsed
            if elapsed >= 5 or info["generation"] == 2:
                print(f"[GC] rank={rank} step={current_step()} gen={info['generation']} "
                      f"collected={info['collected']} uncollectable={info['uncollectable']} "
                      f"ms={elapsed:.3f} start_ns={now - int(elapsed * 1e6)}", flush=True)

    try:
        if disable:
            loader.worker_init_fn = partial(_worker_init, original=init, enabled=enabled)
            gc.disable()
        if timing:
            gc.callbacks.append(observe)
        yield
    finally:
        if timing:
            gc.callbacks.remove(observe)
        if disable:
            loader.worker_init_fn = init
            (gc.enable if enabled else gc.disable)()
        if timing:
            print(f"[GC] rank={rank} collections={count} total_ms={total_ms:.3f} "
                  f"restored_auto={gc.isenabled()}", flush=True)
