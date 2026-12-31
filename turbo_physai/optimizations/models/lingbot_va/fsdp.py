# Adapted from Robbyant/lingbot-va 7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb, Apache-2.0.
import functools
import logging
import torch
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import create_selective_checkpoint_contexts, CheckpointPolicy

def save_matmul(ctx, op, *args, **kwargs):
    if op in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE

def _direct_budget(index, tokens, live_gib, short_sequence=False):
    # Reserve space for pending activations, FSDP gathers, the first backward
    # GEMMs and allocator fragmentation. Before gradient accumulation the model
    # has a much smaller live set, but several gathers may still be outstanding.
    if short_sequence and tokens <= 6144:
        # Retain a few more activations only for short sequences. Keep the
        # same reserve for pending all-gathers, gradients and optimizer state.
        limit = 48.5 - (29 - index) * tokens / 40000
        return index >= 5 and live_gib < limit
    limit = 46.0 - (1.5 if tokens > 7680 else 0) - (29 - index) * tokens / 40000
    return index >= 5 and live_gib < limit


def _adaptive_checkpoint(original, index, short_sequence=False):
    @functools.wraps(original)
    def run(function, *args, **kwargs):
        run.direct = False
        if args and torch.is_grad_enabled():
            x = args[0]
            if (isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.bfloat16
                    and x.ndim == 3 and x.shape[0] == 1 and x.shape[2] == 3072
                    and 2048 <= x.shape[1] <= 9472 and x.shape[1] % 128 == 0
                    and _direct_budget(index, x.shape[1], torch.cuda.memory_allocated(x.device) / 2**30, short_sequence)):
                run.direct = True
                return function(*args, **kwargs)
        return original(function, *args, **kwargs)
    return run


def checkpoint_factory(original, options):
    if set(options)-{'tail_layers', 'sac_layer_interval', 'adaptive_checkpoint'}:raise ValueError('Unknown checkpoint options')
    mode = options.get("adaptive_checkpoint", "off")
    if mode not in ("off", "standard", "short"):
        raise ValueError("adaptive_checkpoint must be off, standard or short")
    tail=options.get('tail_layers',0)
    interval=options.get('sac_layer_interval',1)
    if isinstance(interval,bool) or not isinstance(interval,int) or interval<1:raise ValueError('sac_layer_interval must be positive integer')
    if isinstance(tail,bool) or not isinstance(tail,int) or tail<0:raise ValueError('tail_layers must be nonnegative integer')
    @functools.wraps(original)
    def apply_ac(model):
        if tail>len(model.blocks):raise ValueError('tail_layers exceeds block count')
        short_sequence = mode == "short"
        adaptive = (not tail and interval == 4 and len(model.blocks) == 30
                    and mode != "off"
                    and torch.version.hip and torch.cuda.is_available())
        if adaptive:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            adaptive = (getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"
                        and props.total_memory >= 63 * 2**30)
        logging.info("LingBot adaptive checkpoint: %s", mode if adaptive else "off")
        from . import ffn_lt
        use_lt = ffn_lt.mode() if adaptive else 0
        if use_lt:
            from diffusers.models.activations import GELU
        for i in range(len(model.blocks)-tail):
            kwargs={'preserve_rng_state':False}
            if i % interval == 0:
                kwargs['context_fn']=functools.partial(create_selective_checkpoint_contexts,save_matmul)
            if use_lt and i % interval != 0:
                activation = model.blocks[i].ffn.net[0]
                if type(activation) is GELU and activation.approximate == "tanh":
                    activation.forward = ffn_lt.wrap_activation(activation.forward)
                    kwargs["context_fn"] = ffn_lt.checkpoint_contexts
            model.blocks[i]=checkpoint_wrapper(model.blocks[i],**kwargs)
            if adaptive:
                layer = model.blocks[i]
                layer.checkpoint_fn = _adaptive_checkpoint(layer.checkpoint_fn, i, short_sequence)
    return apply_ac

def residency_factory(original, options):
    allowed = {"reshard_after_forward", "reduce_scatter_max_input_buffers", "forward_prefetch_depth"}
    if set(options) - allowed:
        raise ValueError("Unknown FSDP options")
    depth = options.get("forward_prefetch_depth", 0)
    if type(depth) is not int or depth < 0:
        raise ValueError("forward_prefetch_depth must be a nonnegative integer")
    buffers = options.get("reduce_scatter_max_input_buffers", 1)
    if type(buffers) is not int or buffers < 1:
        raise ValueError("reduce_scatter_max_input_buffers must be a positive integer")
    reshard=options.get('reshard_after_forward',False)
    if type(reshard) is not bool:raise ValueError('reshard_after_forward must be bool')
    @functools.wraps(original)
    def shard_model(model,param_dtype=torch.bfloat16,reduce_dtype=torch.float32):
        policy=MixedPrecisionPolicy(param_dtype=param_dtype,reduce_dtype=reduce_dtype,cast_forward_inputs=False)
        config={'mp_policy':policy,'reshard_after_forward':reshard}
        for block in model.blocks:
            for module in (block.attn1,block.attn2,block.ffn,block):fully_shard(module,**config)
        fully_shard(model,**config)
        if depth:
            from ...common.distributed.fsdp import set_forward_prefetch_order

            # The block owns its norms and modulation, then runs both attentions and FFN.
            order = [[model]]
            for block in model.blocks:
                order.append([block, block.attn1, block.attn2, block.ffn])
            if set_forward_prefetch_order(order, depth):
                model._lingbot_forward_prefetch = True
                logging.info("LingBot FSDP forward_prefetch_depth=%d groups=%d", depth, len(order))
            else:
                logging.warning("FSDP forward prefetch API unavailable, keeping implicit scheduling")
        if buffers > 1:
            from ...common.distributed.fsdp import configure_reduce_scatter
            if not configure_reduce_scatter(model, buffers):
                logging.warning("FSDP lacks set_reduce_scatter_max_input_buffers, keeping default")
            else:
                logging.info("LingBot FSDP reduce_scatter_max_input_buffers=%d", buffers)
        return model
    return shard_model
