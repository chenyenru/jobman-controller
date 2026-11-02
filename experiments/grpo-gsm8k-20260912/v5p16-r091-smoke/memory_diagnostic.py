"""Opt-in memory fixes; no optimizer algorithm or dtype changes."""
import logging
import os
import jax
import optax
from flax import nnx


def enabled():
    return os.environ.get("GEMMA_GRPO_MEMORY_FIXES") == "1"


def memory_checkpoint(stage):
    if enabled():
        jax.effects_barrier()
        logging.warning("GRPO_MEMORY stage=%s devices=%s", stage,
                        [(d.id, d.memory_stats()) for d in jax.local_devices()])


def replace_model_state(model, state):
    """Update every alias instead of retaining an obsolete device model."""
    jax.block_until_ready(state)
    nnx.update(model, state)
    return model


def sharded_optimizer(optimizer):
    def init(params):
        leaves = jax.tree_util.tree_flatten_with_path(params)[0]
        named = [v.sharding for _, v in leaves
                 if isinstance(v.sharding, jax.sharding.NamedSharding)]
        if not named or any(s.mesh != named[0].mesh for s in named):
            raise ValueError("Memory diagnostic requires one explicit optimizer mesh")
        replicated = jax.sharding.NamedSharding(named[0].mesh, jax.sharding.PartitionSpec())
        # Adam mu/nu preserve parameter subtrees, including NNX state paths.
        shapes = jax.eval_shape(optimizer.init, params)
        def placement(path, value):
            matches = [(key, param) for key, param in leaves if key
                       and len(key) <= len(path) and tuple(path[-len(key):]) == tuple(key)]
            if matches:
                _, param = max(matches, key=lambda pair: len(pair[0]))
                if value.shape != param.shape:
                    raise ValueError("Optimizer moment shape differs from parameter")
                return param.sharding
            if value.shape == ():
                return replicated
            raise ValueError("Unmapped optimizer buffer: " + jax.tree_util.keystr(path))
        shardings = jax.tree_util.tree_map_with_path(placement, shapes)
        memory_checkpoint("before_adam_init")
        result = jax.jit(optimizer.init, out_shardings=shardings)(params)
        jax.block_until_ready(result)
        memory_checkpoint("after_adam_init")
        return result
    return optax.GradientTransformationExtraArgs(init, optimizer.update)
