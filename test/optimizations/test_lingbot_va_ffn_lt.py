# SPDX-License-Identifier: BSD-3-Clause
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from turbo_physai.optimizations.models.lingbot_va import ffn_lt


def test_cpu_not_selected_and_no_switch(monkeypatch):
    monkeypatch.delenv("LINGBOT_FFN_LT", raising=False)
    assert ffn_lt.mode() == 0
    assert not ffn_lt.supported(torch.empty(1), None, None)
    x = torch.randn(2, 8)
    assert ffn_lt.wrap_activation(lambda v: v)(x) is x


def test_cache_replay_and_derivatives(monkeypatch):
    torch.manual_seed(471)
    calls = []
    def launch(x, w, b):
        calls.append(x.shape)
        return F.gelu(torch.addmm(b, x, w.t()), approximate="tanh")
    monkeypatch.setattr(ffn_lt, "_launch", launch)
    monkeypatch.setattr(ffn_lt, "_counts", [0, 0, 0])
    first = torch.nn.Linear(8, 16)
    second = torch.nn.Linear(16, 8)
    x = torch.randn(4, 8, requires_grad=True)
    args = (x, *first.parameters(), *second.parameters())
    g = torch.randn_like(x)
    def ffn(x):
        cache, replay = ffn_lt._pass.get()
        act = ffn_lt._CheckpointGelu.apply(x, first.weight, first.bias, cache, replay)
        return second(act)
    # Two outstanding forwards must have independent caches. Recompute in reverse order.
    def run(x):
        return checkpoint(ffn, x, use_reentrant=False, context_fn=ffn_lt.checkpoint_contexts)
    y1, y2 = run(x), run(x * 2)
    ref = lambda t: second(F.gelu(first(t), approximate="tanh"))
    for actual, expected in [(y2, ref(x * 2)), (y1, ref(x))]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual, args, g),
                                   torch.autograd.grad(expected, args, g), rtol=0, atol=0)
    assert len(calls) == 2
    assert ffn_lt.counts() == (2, 2, 2)
    assert ffn_lt._pass.get() is None


def test_no_direct_mode(monkeypatch):
    monkeypatch.setenv("LINGBOT_FFN_LT", "2")
    monkeypatch.setattr(ffn_lt, "_library", lambda: object())
    assert ffn_lt.mode() == 0
