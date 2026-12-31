# SPDX-License-Identifier: BSD-3-Clause
"""Use a shared per-microbatch mask schedule without collective operations."""
import os
import random
from contextlib import contextmanager


def mask_sizes(seed, step, accumulation, micro):
    rng = random.Random(seed + step * accumulation + micro)
    return rng.randint(1, 4), rng.randint(4, 64)


@contextmanager
def synchronized_masks(trainer):
    original = trainer._prepare_input_dict
    local = "_prepare_input_dict" in vars(trainer)
    accumulation = trainer.gradient_accumulation_steps
    seed = getattr(trainer.train_loader.sampler, "seed", 42)
    micro = 0
    trace = os.getenv("ENABLE_TORCH_PROFILER") == "1"
    recorded = []

    def prepare(batch_dict):
        nonlocal micro
        # Preserve the upstream RNG draws for noise and other training operations.
        inputs = original(batch_dict)
        chunk, window = mask_sizes(seed, trainer.step, accumulation, micro)
        inputs["chunk_size"], inputs["window_size"] = chunk, window
        if trace:
            del recorded[:-1]
            recorded.append((trainer.step, micro, chunk, window))
        micro = (micro + 1) % accumulation
        return inputs

    trainer._prepare_input_dict = prepare
    try:
        yield
    finally:
        if local:
            trainer._prepare_input_dict = original
        else:
            del trainer._prepare_input_dict
        if recorded:
            print(f"[MaskSync] rank={trainer.config.rank} last={recorded[-2:]}", flush=True)
