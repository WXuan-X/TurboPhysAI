# Adapted from Robbyant/lingbot-va 7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb, Apache-2.0.
from contextlib import ExitStack
import functools
import gc
import time
import torch
import torch.distributed as dist
from tqdm import tqdm
from train import logger, dist_mean, dist_max

def train(self, *, prepare_fsdp=None, step_timing=False):
    """Main training loop - train by steps instead of epochs."""
    logger.info(f"Starting training for {self.config.num_steps} steps...")
    self.transformer.train()

    progress_bar = tqdm(
        total=self.config.num_steps,
        desc="Training",
        disable=(self.config.rank != 0),
        leave=True,
        dynamic_ncols=True,
        initial=self.step
    )

    self.optimizer.zero_grad()
    accumulated_latent_losses = []
    accumulated_action_losses = []
    step_in_accumulation = 0

    while self.step < self.config.num_steps:
        # Get next batch (handles epoch reset automatically)
        if step_timing:
            fetch_start = time.perf_counter()
            if step_in_accumulation == 0:
                step_start = fetch_start
                epoch = getattr(self.train_loader.sampler, "epoch", None)
                data_ms = peak_fetch_ms = gc_ms = cache_ms = 0.0
        batch = self._get_next_batch()
        if step_timing:
            wait = (time.perf_counter() - fetch_start) * 1000
            data_ms += wait
            peak_fetch_ms = max(peak_fetch_ms, wait)

        if prepare_fsdp is not None:
            prepare_fsdp(step_in_accumulation)
        losses = self._train_step(batch, step_in_accumulation)

        # Accumulate losses for logging
        accumulated_latent_losses.append(losses['latent_loss'])
        accumulated_action_losses.append(losses['action_loss'])
        step_in_accumulation += 1

        # Log and checkpoint when optimizer steps
        if losses['should_log']:
            lr = self.lr_scheduler.get_last_lr()[0]

            # Average accumulated losses
            latent_loss_show = dist_mean(torch.stack(accumulated_latent_losses).sum()).detach().cpu().item()
            action_loss_show = dist_mean(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()
            max_latent_loss_show = dist_max(torch.stack(accumulated_latent_losses).sum()).detach().cpu().item()
            max_action_loss_show = dist_max(torch.stack(accumulated_action_losses).sum()).detach().cpu().item()

            # Clear accumulated losses
            accumulated_latent_losses = []
            accumulated_action_losses = []
            step_in_accumulation = 0

            torch.cuda.synchronize()
            if self.config.gc_interval > 0 and self.step % self.config.gc_interval == 0:
                before_cache = time.perf_counter()
                torch.cuda.empty_cache()
                before_gc = time.perf_counter()
                gc.collect()
                cache_ms = (before_gc - before_cache) * 1000
                gc_ms = (time.perf_counter() - before_gc) * 1000

            if self.config.rank == 0:
                total_norm = losses['total_norm']
                progress_bar.n += 1
                progress_bar.set_postfix({
                    'latent_loss': f'{latent_loss_show:.4f}',
                    'action_loss': f'{action_loss_show:.4f}',
                    'step': self.step,
                    'grad_norm': f'{total_norm.item():.2f}',
                    'lr': f'{lr:.2e}'
                })
                if self.config.enable_wandb:
                    self.wandb.log({
                        'loss_metrics/global_avg_video_loss': latent_loss_show,
                        'loss_metrics/global_avg_action_loss': action_loss_show,
                        'loss_metrics/global_max_video_loss': max_latent_loss_show,
                        'loss_metrics/global_max_action_loss': max_action_loss_show,
                        'grad_norm': total_norm.item(),
                        'lr': lr,
                    }, step=self.step)

            self.step += 1

            if self.step % self.config.save_interval == 0:
                if self.config.rank == 0:
                    logger.info(f"Starting save model at step {self.step}")
                self.save_checkpoint()

        if losses['should_log'] and dist.is_initialized():
            dist.barrier()
        if step_timing and losses['should_log']:
            wall_ms = (time.perf_counter() - step_start) * 1000
            changed = epoch != getattr(self.train_loader.sampler, "epoch", None)
            print(f"[StepTiming] rank={self.config.rank} step={self.step - 1} "
                  f"wall_ms={wall_ms:.2f} data_ms={data_ms:.2f} peak_fetch_ms={peak_fetch_ms:.2f} "
                  f"epoch_change={int(changed)} cache_ms={cache_ms:.2f} gc_ms={gc_ms:.2f}",
                  flush=True)

    progress_bar.close()
    logger.info("Training completed!")

def sync_wrapper(original, options):
    if set(options) - {"length_balancing", "disable_auto_gc", "gc_timing", "sync_mask_sizes",
                       "persistent_workers", "libero_gfx936_balance", "step_timing",
                       "interstep_balance",
                       "retain_params_during_accumulation"}:
        raise ValueError("Unknown train_sync options")
    balance = options.get("length_balancing", False)
    disable = options.get("disable_auto_gc", False)
    timing = options.get("gc_timing", False)
    for key, value in options.items():
        if type(value) is not bool:
            raise ValueError(f"{key} must be bool")
    @functools.wraps(original)
    def wrapped(self):
        from .affinity import apply_thread_affinity
        apply_thread_affinity()
        accumulate = self.gradient_accumulation_steps > 1
        run = train if accumulate else original
        if accumulate and options.get("step_timing", False):
            run = functools.partial(run, step_timing=True)
        if (accumulate and options.get("persistent_workers", False)
                and getattr(self, "train_loader_iter", None) is None):
            from .sampling import persistent_loader
            self.train_loader = persistent_loader(self.train_loader)
        if balance and accumulate:
            from .sampling import install_length_balancing
            # Use shared configuration only. A rank-local device check could
            # produce inconsistent permutations on heterogeneous machines.
            cfg = self.config
            from .step_balance import _tuned_profile
            work = (options.get("libero_gfx936_balance", False)
                    and _tuned_profile()
                    and options.get("sync_mask_sizes", False)
                    and options.get("retain_params_during_accumulation", False)
                    and cfg.world_size == 8 and self.gradient_accumulation_steps == 10
                    and getattr(cfg, "height", None) == getattr(cfg, "width", None) == 128
                    and getattr(cfg, "action_dim", None) == 30
                    and getattr(cfg, "action_per_frame", None) == 4
                    and len(getattr(cfg, "obs_cam_keys", ())) == 2)
            total_steps = None
            if work and options.get("interstep_balance", False) and self.step == 0:
                total_steps = cfg.num_steps
            install_length_balancing(self.train_loader, self.gradient_accumulation_steps,
                                     balance_work=work, total_steps=total_steps)
        with ExitStack() as stack:
            if disable or timing:
                from ...common.gc_control import training_gc
                stack.enter_context(training_gc(
                    self.train_loader, rank=self.config.rank, current_step=lambda: self.step,
                    disable=disable and self.config.gc_interval > 0, timing=timing,
                ))
            if options.get("sync_mask_sizes", False) and self.config.world_size > 1:
                from .mask_sync import synchronized_masks
                stack.enter_context(synchronized_masks(self))
            if (accumulate and options.get("retain_params_during_accumulation", False)
                    and self.config.world_size > 1):
                from ...common.distributed.fsdp import retain_during_accumulation
                if callable(getattr(self.transformer, "set_reshard_after_backward", None)):
                    steps = self.gradient_accumulation_steps
                    prepare = stack.enter_context(retain_during_accumulation(self.transformer, steps))
                    logger.info("LingBot FSDP retaining parameters across %d microbatches", steps)
                    return run(self, prepare_fsdp=prepare)
                logger.warning("FSDP lacks set_reshard_after_backward, keeping default")
            # An outer FSDP prefetch can also change profiler scope counts
            # during recomputation when accumulation reuse is disabled.
            if getattr(getattr(self, "transformer", None), "_lingbot_forward_prefetch", False):
                from ...common.distributed.fsdp import _fsdp_profiler_annotations
                stack.enter_context(_fsdp_profiler_annotations())
            return run(self)
    return wrapped
