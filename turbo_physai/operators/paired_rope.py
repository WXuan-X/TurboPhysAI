# SPDX-License-Identifier: BSD-3-Clause
"""Pairwise rotary embedding for contiguous BH-dimension-last activations."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_pairs(X, F, Y, WIDTH: tl.constexpr, D: tl.constexpr,
                  BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    tile = tl.program_id(0)
    pos = tile * BLOCK + tl.arange(0, BLOCK)
    freq_pos = tile // (WIDTH // BLOCK) * D + tl.arange(0, BLOCK) % D
    x = tl.load(X + pos).to(tl.float32)
    f = tl.load(F + freq_pos)
    u, v = tl.split(tl.reshape(x, (BLOCK // 2, 2)).to(tl.float64))
    c, s = tl.split(tl.reshape(f, (BLOCK // 2, 2)).to(tl.float64))
    if BACKWARD:
        real, imag = v * s + u * c, v * c - u * s
    else:
        real, imag = u * c - v * s, u * s + v * c
    pair = tl.join(real.to(tl.float32), imag.to(tl.float32))
    tl.store(Y + pos, tl.reshape(pair, (BLOCK,)))


def _run(x, freqs, backward):
    width = x.size(2) * x.size(3)
    block = 1024
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _rotate_pairs[(x.numel() // block,)](
            x, torch.view_as_real(freqs), out, width, x.size(3),
            block, backward, num_warps=4,
        )
    return out


class _PairRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, freqs):
        ctx.save_for_backward(freqs)
        return _run(x, freqs, False)

    @staticmethod
    def backward(ctx, grad):
        (freqs,) = ctx.saved_tensors
        return _run(grad.contiguous(), freqs, True), None


def rotate_or_fallback(x, freqs, fallback):
    if (x.is_cuda and x.ndim == 4 and x.dtype == torch.bfloat16
            and freqs.device == x.device and freqs.dtype == torch.complex64
            and x.shape[2:] == (24, 128) and freqs.shape == (*x.shape[:2], 1, 64)
            and x.is_contiguous() and freqs.is_contiguous() and not freqs.is_conj()
            and 0 < x.numel() < 2**31 and not freqs.requires_grad
            and not torch.compiler.is_compiling()):
        return _PairRoPE.apply(x, freqs)
    return fallback(x, freqs)
