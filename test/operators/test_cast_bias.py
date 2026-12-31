# SPDX-License-Identifier: BSD-3-Clause
from contextlib import nullcontext
import os
from unittest.mock import patch

import pytest
import torch

from turbo_physai.operators import cast_bias_add
from turbo_physai.operators import cast_bias


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,bias_shape", [
    ((1, 5, 6, 3072), (1, 1, 6, 3072)),
    ((2, 7, 3, 65), (3, 65)),
    ((5, 47), ()),
])
def test_fused_cast_bias(dtype, shape, bias_shape):
    interpret = os.getenv("TRITON_INTERPRET") == "1"
    if cast_bias.triton is None or not (interpret or torch.cuda.is_available()):
        pytest.skip("Requires Triton interpreter or accelerator")
    device = "cpu" if interpret else "cuda"
    x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    for kind in (dtype, torch.float32):
        bias = torch.randn(bias_shape, device=device, dtype=kind, requires_grad=True)
        ctx = patch.object(torch.cuda, "device", return_value=nullcontext()) if interpret else nullcontext()
        with ctx:
            fn = cast_bias._CastBiasAdd.apply if interpret else cast_bias_add
            y = fn(x, bias)
        assert "CastBiasAdd" in type(y.grad_fn).__name__
        ref = bias + x.float()
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        grad = torch.randn_like(y)
        actual = torch.autograd.grad(y, (x, bias), grad)
        expected = torch.autograd.grad(ref, (x, bias), grad)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fallback_broadcast_and_views():
    x = torch.randn(2, 5, 3, dtype=torch.bfloat16).transpose(1, 2)
    for val in (x, x.contiguous(), x[:0]):
        bias = torch.randn(1, 3, 1)
        torch.testing.assert_close(cast_bias_add(val, bias), bias + val.float())


def test_bias_shape_mismatch():
    with pytest.raises(RuntimeError):
        cast_bias_add(torch.ones(2, 3), torch.ones(4))



def test_noncontiguous_gradient():
    if os.getenv("TRITON_INTERPRET") != "1" and not torch.cuda.is_available():
        pytest.skip("Requires Triton interpreter or accelerator")
    interpret = os.getenv("TRITON_INTERPRET") == "1"
    device = "cpu" if interpret else "cuda"
    x = torch.randn(1, 7, 6, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    bias = torch.randn(1, 1, 6, 64, device=device, dtype=x.dtype, requires_grad=True)
    grad = torch.randn(1, 6, 7, 64, device=device).transpose(1, 2)
    ctx = patch.object(torch.cuda, "device", return_value=nullcontext()) if interpret else nullcontext()
    with ctx:
        y = cast_bias._CastBiasAdd.apply(x, bias)
    actual = torch.autograd.grad(y, (x, bias), grad)
    expected = torch.autograd.grad(bias + x.float(), (x, bias), grad)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
