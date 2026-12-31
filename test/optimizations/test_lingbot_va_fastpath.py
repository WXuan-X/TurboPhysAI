# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch

from turbo_physai.optimizations.models.lingbot_va.fsdp import _adaptive_checkpoint, _direct_budget
from turbo_physai.optimizations.models.lingbot_va.pointwise import (
    biased_modulation, biased_residual, gated_residual, modulation,
)


def test_activation_budget():
    assert not _direct_budget(4, 4096, 32)
    assert _direct_budget(12, 4096, 42)
    assert not _direct_budget(12, 4096, 48)
    assert not _direct_budget(12, 9472, 42)
    assert not _direct_budget(29, 9472, 45)
    assert _direct_budget(12, 4096, 46, short_sequence=True)
    assert not _direct_budget(12, 9472, 50, short_sequence=True)


def test_cpu_delegates_checkpoint():
    calls = []

    def prior(fn, x, **kwargs):
        calls.append(kwargs)
        return fn(x, **kwargs)

    run = _adaptive_checkpoint(prior, 24)
    assert run(torch.add, torch.ones(1), other=3).item() == 4
    assert calls == [dict(other=3)]
    assert not run.direct


def test_inlined_modulation_and_gate():
    torch.manual_seed(19)
    x, branch, shift, scale, gate = (
        torch.randn(1, 16, 64, dtype=torch.bfloat16, requires_grad=True)
        for _ in range(5)
    )
    bs, bh, bg = (torch.randn(1, 1, 64, requires_grad=True) for _ in range(3))
    norm = torch.nn.LayerNorm(64, elementwise_affine=False)
    y = modulation(norm, x, scale.float() + bs, shift.float() + bh)
    ref = gated_residual(y, branch, gate.float() + bg)
    out = biased_residual(biased_modulation(norm, x, scale, shift, bs, bh), branch, gate, bg)
    inputs = (x, branch, shift, scale, gate, bs, bh, bg)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), inputs),
                               torch.autograd.grad(ref.sum(), inputs), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires HIP")
def test_pair_rope_forward_and_backward():
    from turbo_physai.operators.paired_rope import rotate_or_fallback
    from turbo_physai.optimizations.models.lingbot_va.rotary import rotary_real

    x = torch.randn(1, 159, 24, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    f = torch.randn(1, 159, 1, 64, device="cuda", dtype=torch.complex64)
    g = torch.randn_like(x)
    out = rotate_or_fallback(x, f, lambda *args: pytest.fail("unexpected fallback"))
    ref = rotary_real(x, f)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(out, x, g), torch.autograd.grad(ref, x, g),
                               atol=0, rtol=0)
    f.requires_grad_()
    assert rotate_or_fallback(x, f, lambda *_: "fallback") == "fallback"
