# SPDX-License-Identifier: BSD-3-Clause
"""Group similar video lengths and optionally balance optimizer steps within an epoch."""

import inspect
import logging
import random

import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, Sampler


class LengthBalancedSampler(Sampler[int]):
    """Use the original sampler as the epoch clock for Trainer._get_next_batch."""

    def __init__(self, source, lengths, accumulation, *, balance_work=False, total_steps=None):
        if len(lengths) != len(source.dataset) or any(n <= 0 for n in lengths):
            raise ValueError("Expected one positive frame count per training sample")
        self.balance_work = balance_work
        self.total_steps = total_steps if balance_work else None
        self._plans = {}
        self.source = source
        self.lengths = lengths
        self.accumulation = accumulation

    def __len__(self):
        return len(self.source)

    def _windows(self, epoch):
        source = self.source
        world = source.num_replicas
        seed = source.seed + epoch
        # Reproduce DistributedSampler's global order, including padding, before
        # choosing ranks. Local RNGs leave model and noise generation untouched.
        indices = torch.randperm(
            len(self.lengths), generator=torch.Generator().manual_seed(seed)
        ).tolist()
        if source.total_size > len(indices):
            missing = source.total_size - len(indices)
            indices.extend((indices * ((missing + len(indices) - 1) // len(indices)))[:missing])
        else:
            del indices[source.total_size:]

        rng = random.Random(seed)
        start = 0
        while start < len(self):
            # The trainer carries partial accumulation across epoch boundaries.
            offset = (epoch * len(self) + start) % self.accumulation
            end = min(len(self), start + self.accumulation - offset)
            window = indices[start * world:end * world]
            window.sort(key=self.lengths.__getitem__)
            rows = [window[i:i + world] for i in range(0, len(window), world)]
            rng.shuffle(rows)
            for row in rows:
                rng.shuffle(row)
            yield start, rows
            start = end

    def _plan(self, epoch):
        """Keep each epoch and the final consumed prefix independently reproducible."""
        if self.total_steps is None or len(self) < self.accumulation:
            return self._windows(epoch)
        if epoch not in self._plans:
            from .interstep import spread_steps

            windows = list(self._windows(epoch))
            first = epoch * len(self)
            stop = min(len(self), self.total_steps * self.accumulation - first)
            if stop > 0:
                rows = [row for _, group in windows for row in group]
                rows[:stop] = spread_steps(rows[:stop], self.lengths, self.source.seed,
                                           first, self.accumulation)
                windows = [(start, rows[start:start + len(group)]) for start, group in windows]
            # Split steps need adjacent epochs; prefetch must not advance a
            # mutable schedule or recompute the next plan at the epoch switch.
            if len(self._plans) >= 3:
                del self._plans[next(iter(self._plans))]
            self._plans[epoch] = windows
        return iter(self._plans[epoch])

    def __iter__(self):
        epoch = self.source.epoch
        size = len(self)
        acc = self.accumulation
        for start, rows in self._plan(epoch):
            if self.balance_work and size >= acc:
                from .step_balance import balance_rows
                # Reconstruct the other fragment of a split optimizer step
                # from the epoch seed, even after prefetch or set_epoch().
                first = epoch * size + start
                offset = first % acc
                count = len(rows)
                if offset:
                    _, previous = list(self._plan(epoch - 1))[-1]
                    rows = previous + rows
                elif count < acc:
                    _, following = next(self._plan(epoch + 1))
                    rows = rows + following
                rows = balance_rows(rows, self.lengths, self.source.seed, first - offset, acc)
                rows = rows[offset:offset + count]
            for row in rows:
                yield row[self.source.rank]


def persistent_loader(loader):
    """Rebuild the standard map-style loader before its first iteration."""
    if (type(loader) is not DataLoader or loader.num_workers == 0
            or loader.persistent_workers or getattr(loader, "_iterator", None) is not None
            or type(loader.batch_sampler) is not BatchSampler
            or loader.batch_sampler.sampler is not loader.sampler
            or type(loader.sampler) is not DistributedSampler or loader.batch_size != 1):
        return loader
    fields = ("batch_size", "sampler", "num_workers", "collate_fn", "pin_memory",
              "drop_last", "timeout", "worker_init_fn", "multiprocessing_context",
              "generator", "prefetch_factor", "pin_memory_device", "in_order")
    params = inspect.signature(DataLoader).parameters
    kwargs = {k: getattr(loader, k) for k in fields if k in params and hasattr(loader, k)}
    return DataLoader(loader.dataset, persistent_workers=True, **kwargs)


def install_length_balancing(loader, accumulation, *, balance_work=False, total_steps=None):
    source = loader.sampler
    if type(source) is not DistributedSampler or source.num_replicas <= 1:
        return
    batch = loader.batch_sampler
    if isinstance(batch, BatchSampler) and isinstance(batch.sampler, LengthBalancedSampler):
        return
    if (loader.batch_size != 1 or not source.shuffle or type(batch) is not BatchSampler
            or batch.sampler is not source):
        logging.warning("Length balancing requires shuffled distributed batches of size 1")
        return
    datasets = getattr(loader.dataset, "_datasets", ())
    if not datasets or any(not hasattr(ds, "new_metas") for ds in datasets):
        logging.warning("Missing LingBot video metadata, retaining original sampler")
        return
    # Metadata follows MultiLatentLeRobotDataset index order. No latent file reads.
    lengths = [
        meta["end_frame"] - meta["start_frame"]
        for ds in datasets for meta in ds.new_metas
    ]
    batch.sampler = LengthBalancedSampler(source, lengths, accumulation,
                                          balance_work=balance_work, total_steps=total_steps)
    if source.rank == 0:
        logging.info("LingBot length balancing enabled: %d samples, %d ranks, accumulation=%d work=%s interstep=%s",
                     len(lengths), source.num_replicas, accumulation, balance_work, total_steps is not None)
