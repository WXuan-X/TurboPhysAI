# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Mixed-precision broadcast addition for modulation and other channel biases."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _cast_bias_add_kernel(x, bias, out, n, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = idx < n
        value = tl.load(x + idx, mask=valid, other=0).to(tl.float32)
        offset = tl.load(bias + idx % WIDTH).to(tl.float32)
        tl.store(out + idx, value + offset, mask=valid)


class _CastBiasAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias):
        ctx.x_dtype = x.dtype
        ctx.bias_dtype = bias.dtype
        ctx.bias_shape = bias.shape
        out = torch.empty_like(x, dtype=torch.float32)
        block = 1024
        with torch.cuda.device(x.device):
            _cast_bias_add_kernel[(triton.cdiv(x.numel(), block),)](
                x, bias, out, x.numel(), bias.numel(), block, num_warps=4
            )
        return out

    @staticmethod
    def backward(ctx, grad):
        dx = grad.to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
        db = grad.sum_to_size(ctx.bias_shape).to(ctx.bias_dtype) if ctx.needs_input_grad[1] else None
        return dx, db


def cast_bias_add(x, bias):
    """Compute bias + x.float(), fusing the conversion for contiguous trailing biases."""
    if (triton is not None and x.is_cuda and x.device == bias.device
            and x.dtype in (torch.float16, torch.bfloat16)
            and bias.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and x.is_contiguous() and bias.is_contiguous()
            and 0 < x.numel() < 2**31 and bias.numel() > 0
            and bias.ndim <= x.ndim and not torch.compiler.is_compiling()):
        # After leading ones, the bias must match a full suffix, with no holes.
        suffix = tuple(bias.shape)
        while suffix and suffix[0] == 1:
            suffix = suffix[1:]
        if not suffix or x.shape[-len(suffix):] == suffix:
            return _CastBiasAdd.apply(x, bias)
    return bias + x.float()
