# SPDX-License-Identifier: BSD-3-Clause
"""FSDP2 scheduling for a fixed sequence of sharded modules."""

from contextlib import contextmanager


def set_forward_prefetch_order(groups, depth):
    """Issue all-gathers for upcoming groups from their outermost FSDP peers.

    Each group starts with an FSDP module outside its checkpointed region.
    Descendants may replay during recomputation, so never issue prefetches
    from them. Groups must execute once, in the same order on all ranks.
    """
    if type(depth) is not int or depth < 0:
        raise ValueError("forward_prefetch_depth must be a nonnegative integer")
    groups = [list(group) for group in groups]
    if any(not group for group in groups):
        raise ValueError("empty FSDP prefetch group")
    modules = [module for group in groups for module in group]
    if len({id(module) for module in modules}) != len(modules):
        raise ValueError("FSDP prefetch order contains a repeated module")
    setters = [getattr(g[0], "set_modules_to_forward_prefetch", None) for g in groups]
    if not all(callable(setter) for setter in setters):
        return False
    for i, setter in enumerate(setters):
        if depth == 0:
            targets = []
        elif i == 0:
            targets = [m for group in groups[1:depth + 1] for m in group]
        elif i + depth < len(groups):
            targets = groups[i + depth]
        else:
            targets = []
        setter(targets)
    return True


@contextmanager
def _fsdp_profiler_annotations():
    # FSDP can emit a different number of profiler scopes on recompute
    # when parameters already reside on the device. They must execute
    # on both passes but do not produce tensors for SAC to save or replay.
    import torch
    from torch.utils import checkpoint

    ignored = getattr(checkpoint, "SAC_IGNORED_OPS", None)
    if not isinstance(ignored, set):
        yield
        return
    annotations = {
        torch.ops.profiler._record_function_enter_new.default,
        torch.ops.profiler._record_function_exit._RecordFunction,
    }
    added = annotations - ignored
    ignored.update(added)
    try:
        yield
    finally:
        ignored.difference_update(added)


@contextmanager
def retain_during_accumulation(model, steps):
    """Keep unsharded parameters between backwards, reshard before each update.

    Expects the default reshard-after-backward policy and no optimizer or
    checkpoint writes inside an accumulation window. Call the returned
    function before each forward with the zero-based microbatch index.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    setter = model.set_reshard_after_backward
    retained = False

    def prepare(index):
        nonlocal retained
        if not 0 <= index < steps:
            raise ValueError("invalid microbatch index")
        keep = index < steps - 1
        if retained != keep:
            setter(not keep, recurse=True)
            retained = keep

    try:
        with _fsdp_profiler_annotations():
            yield prepare
    finally:
        if retained:
            setter(True, recurse=True)


def configure_reduce_scatter(model, buffers):
    """Use the public FSDP2 API only when exposed by the installed build."""
    if type(buffers) is not int or buffers < 1:
        raise ValueError("buffers must be a positive integer")
    setter = getattr(model, "set_reduce_scatter_max_input_buffers", None)
    if not callable(setter):
        return False
    setter(buffers, recurse=True)
    return True
