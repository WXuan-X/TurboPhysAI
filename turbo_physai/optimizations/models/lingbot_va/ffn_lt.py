# SPDX-License-Identifier: BSD-3-Clause
"""hipBLASLt GELU_BIAS for a single FFN projection in a checkpointed block."""
import contextlib
import contextvars
import ctypes
import functools
import os
from pathlib import Path
import torch

_pass = contextvars.ContextVar("lt_ffn_pass", default=None)
_counts = [0, 0, 0]


def counts():
    return tuple(_counts)


@functools.lru_cache(None)
def _library():
    path = os.getenv("LINGBOT_FFN_LT_LIBRARY")
    if not path or not torch.version.hip or os.getenv("LINGBOT_GEMM_PROFILE") != "gfx936-54b2dd1c":
        return None
    call = ctypes.CDLL(str(Path(path).resolve())).gelu_lt
    call.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6
    call.restype = ctypes.c_int
    return call


def mode():
    selected = os.getenv("LINGBOT_FFN_LT", "0")
    if selected == "1" and _library() is not None:
        return 1
    return 0


@contextlib.contextmanager
def _scope(cache, replay):
    token = _pass.set((cache, replay))
    try:
        yield
    finally:
        _pass.reset(token)


def checkpoint_contexts():
    # One cache per checkpoint invocation. Do not attach activations to modules.
    cache = {}
    return _scope(cache, False), _scope(cache, True)


def _launch(x, weight, bias):
    y = x.new_empty((x.shape[0], weight.shape[0]))
    with torch.cuda.device(x.device):
        ret = _library()(x.size(0), weight.size(0), x.size(1), 10533,
                         x.data_ptr(), weight.data_ptr(), bias.data_ptr(),
                         y.data_ptr(), None, torch.cuda.current_stream().cuda_stream)
    if ret != 0:
        raise RuntimeError(f"hipBLASLt GELU_BIAS solution 10533 returned {ret}")
    return y


class _CheckpointGelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, cache, replay):
        ctx.save_for_backward(x, weight, bias)
        if replay:
            # FC2 needs the original, rounded activation for its weight gradient.
            _counts[1] += 1
            return cache.pop("activation")
        y = _launch(x, weight, bias)
        cache["activation"] = y.detach()
        _counts[0] += 1
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, bias = ctx.saved_tensors
        # Ordinary checkpoint replay would run this matmul and GELU. Defer
        # only the matmul to backward and keep the original BF16 derivative.
        z = torch.addmm(bias, x, weight.t())
        dz = torch.ops.aten.gelu_backward.default(dy, z, approximate="tanh")
        del z
        _counts[2] += 1
        return dz.mm(weight), dz.t().mm(x), dz.sum(0), None, None


def supported(x, w, b):
    return (x.is_cuda and x.ndim == 3 and x.size(0) == 1 and x.size(2) == 3072
            and 2048 <= x.size(1) <= 6144 and x.size(1) % 128 == 0
            and w.shape == (14336, 3072) and b is not None and b.shape == (14336,)
            and all(t.dtype == torch.bfloat16 and t.device == x.device and t.is_contiguous()
                    for t in (x, w, b))
            and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx936")


def wrap_activation(original):
    @functools.wraps(original)
    def forward(hidden_states):
        state = _pass.get()
        if state is None:
            return original(hidden_states)
        cache, replay = state
        proj = original.__self__.proj
        w, b = proj.weight, proj.bias
        if not replay:
            # Checkpoint replay must make the same decision at a memory boundary.
            cache["selected"] = (supported(hidden_states, w, b)
                                 and torch.cuda.memory_allocated(hidden_states.device) < 50 * 2**30)
        if not cache["selected"]:
            return original(hidden_states)
        x = hidden_states.view(-1, 3072)
        return _CheckpointGelu.apply(x, w, b, cache, replay).view(1, -1, 14336)
    return forward
