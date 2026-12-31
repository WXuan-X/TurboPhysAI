# SPDX-License-Identifier: BSD-3-Clause
"""Control cyclic GC only for the training process."""

import gc
from contextlib import contextmanager
from functools import partial


def _worker_init(worker_id, *, original, enabled):
    # Forked DataLoader workers otherwise inherit the trainer's GC policy.
    if enabled:
        gc.enable()
    if original is not None:
        original(worker_id)


@contextmanager
def training_gc(loader):
    """Pause automatic GC for the training loop and restore the caller's policy."""
    enabled = gc.isenabled()
    init = loader.worker_init_fn
    try:
        loader.worker_init_fn = partial(_worker_init, original=init, enabled=enabled)
        gc.disable()
        yield
    finally:
        loader.worker_init_fn = init
        (gc.enable if enabled else gc.disable)()
