# SPDX-License-Identifier: BSD-3-Clause
from types import SimpleNamespace

import torch
import turbo_physai.operators as operators
from turbo_physai.optimizations.models.lingbot_va.pointwise import pointwise_wrapper


def test_cast_bias_switch(monkeypatch):
    monkeypatch.delenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", raising=False)
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    calls = []
    actual = operators.cast_bias_add

    def check(x, bias):
        calls.append(tuple(bias.shape))
        return actual(x, bias)

    monkeypatch.setattr(operators, "cast_bias_add", check)
    block = SimpleNamespace(
        norm1=torch.nn.LayerNorm(16), norm2=torch.nn.LayerNorm(16),
        norm3=torch.nn.LayerNorm(16), ffn=torch.nn.Identity(),
        attn1=lambda q, *args, **kwargs: q, attn2=lambda q, *args, **kwargs: q,
        scale_shift_table=torch.randn(1, 6, 16, dtype=torch.bfloat16, requires_grad=True),
    )
    x = torch.randn(1, 7, 16, dtype=torch.bfloat16, requires_grad=True)
    t = torch.randn(1, 7, 6, 16, dtype=x.dtype, requires_grad=True)
    results = []
    for fuse in (False, True):
        forward = pointwise_wrapper(lambda: None, {"fuse_cast_bias": fuse})
        y = forward(block, x, x, t, None)
        results.append((y, *torch.autograd.grad(y.sum(), (x, t, block.scale_shift_table))))
    assert calls == [(1, 1, 6, 16)]
    torch.testing.assert_close(*results, rtol=0, atol=0)
