# SPDX-License-Identifier: BSD-3-Clause
"""Run with python -m tools.benchmark_cast_bias on an idle HCU."""
import argparse
import statistics
import torch
from turbo_physai.operators import cast_bias_add


def reference(x, bias):
    return bias + x.float()


def benchmark(tokens, repeats):
    x = torch.randn(1, tokens, 6, 3072, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(1, 1, 6, 3072, device=x.device, dtype=x.dtype)
    assert torch.equal(reference(x, bias), cast_bias_add(x, bias))
    for fn in (reference, cast_bias_add):
        for _ in range(5):
            fn(x, bias)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
        for event in events[:-1]:
            event.record()
            fn(x, bias)
        events[-1].record()
        torch.cuda.synchronize()
        times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20
        print(f"{fn.__name__} tokens={tokens} median_ms={statistics.median(times):.4f} "
              f"peak_delta_MiB={peak:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[4992, 5120])
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.tokens) < 1:
        parser.error("tokens and repeats must be positive")
    for tokens in args.tokens:
        benchmark(tokens, args.repeats)
