"""Opt-in, single-host Tunix gradient accumulation and Optax updates on CPU.

CPU arrays, not TPU pinned_host arrays, make the arithmetic placement explicit.
The TPU computes one microbatch's gradients; only parameters return to the TPU.
No algorithm, dtype, clipping, loss normalization or schedule changes are made.
"""
from __future__ import annotations

import functools
import hashlib
import logging
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx



def graph_fingerprint(model):
    # NNX can carry unhashable static configuration in its graph metadata.
    # Diagnostics must never interrupt a valid training call.
    try:
        return hashlib.sha256(repr(nnx.graphdef(model)).encode()).hexdigest()
    except Exception as exc:
        return 'unavailable:'+type(exc).__name__


def enabled():
    return os.environ.get("GEMMA_GRPO_HOST_OPTIMIZER") == "1"


def cpu_sharding():
    if jax.process_count() != 1:
        raise RuntimeError("Host optimizer supports single-host training only")
    return jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])


def assert_cpu(tree):
    for x in jax.tree.leaves(tree):
        if isinstance(x, jax.Array) and any(d.platform != "cpu" for d in x.devices()):
            raise RuntimeError("Optimizer/accumulator unexpectedly resides on accelerator")


def to_cpu(tree):
    """One blocking leaf transfer at a time; never duplicate replicated shards."""
    destination = cpu_sharding()
    def move(x):
        if not isinstance(x, jax.Array):
            return x
        if not x.is_fully_addressable:
            raise RuntimeError("Host optimizer requires fully addressable parameter shards")
        with jax.transfer_guard("allow"):
            result = jax.device_put(x, destination)
            result.block_until_ready()
        return result
    return jax.tree.map(move, tree)


def host_zeros_like(value, dtype=None):
    # Shape-only init: zeros_like(TPU_array) would inherit its device placement.
    with jax.default_device(next(iter(cpu_sharding().device_set))):
        return jnp.zeros(value.shape, dtype=dtype or value.dtype)


def host_optimizer(tx):
    """Keep NNX's ordinary optimizer/checkpoint state, initializing on CPU."""
    def init(params):
        shapes = jax.eval_shape(tx.init, params)
        parameter_bytes = sum(x.size * x.dtype.itemsize for x in jax.tree.leaves(params))
        moment_bytes = sum(np.prod(x.shape) * x.dtype.itemsize for x in jax.tree.leaves(shapes))
        accumulator_bytes = sum(x.size * 4 for x in jax.tree.leaves(params))
        # CPU update donates the model, optimizer and accumulator buffers. Budget
        # one persistent moment tree and accumulator, two parameter-sized trees
        # for CPU weights/gradients plus another two for temporaries, and one
        # additional FP32 accumulator-sized temporary. Keep 20% free separately.
        # Donation aliases are checked in the focused compiled-memory regression.
        required = int(moment_bytes + 4 * parameter_bytes + 2 * accumulator_bytes)
        available = next(int(line.split()[1]) * 1024 for line in
                         Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        if required > available * 0.8:
            raise RuntimeError(f"Host optimizer RAM gate: estimated {required} bytes, "
                               f"available {available}; keep 20% reserve")
        logging.warning("HOST_OPTIMIZER init parameter_bytes=%s moment_bytes=%s "
                        "accumulator_bytes=%s estimated_peak_bytes=%s available_bytes=%s",
                        parameter_bytes, moment_bytes, accumulator_bytes, required, available)
        # Execute the original init on CPU with shape-only synthetic params. This
        # preserves nonzero counters/hyperparameters and the exact state topology.
        # This adapter is restricted by the launcher to the pinned MaxText Adam
        # chain. Its initialization is shape-only (validated against zeros/ones).
        specs = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), params)
        def allocate():
            zeros = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), specs)
            return tx.init(zeros)
        result = jax.jit(allocate, out_shardings=cpu_sharding())()
        jax.block_until_ready(result)
        assert_cpu(result)
        return result
    return optax.GradientTransformationExtraArgs(init, tx.update)


def train_and_eval(trainer, skip_jit=False, cache_nnx_graph=False):
    """Split the pinned PeftTrainer step at the gradient boundary."""
    from tunix.sft import peft_trainer, utils

    cpu = cpu_sharding()
    if trainer.create_train_step_fn().__func__ is not peft_trainer.PeftTrainer._train_step:
        raise RuntimeError("Host optimizer does not support a custom train-step override")
    if skip_jit:
        raise RuntimeError("Host optimizer requires its split JIT boundary")
    if trainer._jitted_train_step_fn is not None:
        return trainer._jitted_train_step_fn, trainer._jitted_eval_step_fn

    wrt = nnx.LoRAParam if trainer._lora_enabled else nnx.Param
    fast = (trainer.config.get_with_default("gradient_accumulation_steps", 1) == 1
            and trainer.config.max_seq_token_per_tpu is None)
    # Checkpoint restoration may have changed placement. Move restored moments
    # back to CPU rather than reinitializing or resetting the step counter.
    nnx.update(trainer.optimizer, to_cpu(nnx.state(trainer.optimizer)))
    nnx.update(trainer.grad_accumulator, to_cpu(nnx.state(trainer.grad_accumulator)))

    grad_shardings = jax.tree.map(
        lambda x: x[...].sharding.with_memory_kind("device"), nnx.state(trainer.model, wrt),
        is_leaf=lambda x: isinstance(x, nnx.Variable))

    @functools.partial(nnx.jit, out_shardings=(None, None, grad_shardings, None, None))
    def backward(model, inputs):
        inputs = trainer.gen_model_input_fn(inputs)
        @functools.wraps(trainer.loss_fn)
        def loss_fn(model, *args, **kwargs):
            out = trainer.loss_fn(model, *args, **kwargs)
            if isinstance(out, utils.LossOutput):
                return out.primary_loss.unreduced_sum, out
            if trainer._has_aux:
                return out[0], out[1]
            return out, None
        diff = nnx.DiffState(0, wrt)
        (loss, aux), grads = nnx.value_and_grad(loss_fn, argnums=diff, has_aux=True)(model, **inputs)
        weighted = isinstance(aux, utils.LossOutput)
        denom = aux.primary_loss.denominator if weighted else jnp.asarray(1., jnp.float32)
        if weighted:
            loss, aux = aux.primary_loss.compute(), aux.aux_metrics
        return loss, aux, grads, denom, weighted

    @functools.partial(nnx.jit, donate_argnames=("accumulator",))
    def accumulate(accumulator, grads, denom):
        accumulator.add(grads, denom=denom)

    @functools.partial(nnx.jit, donate_argnames=("cpu_model", "optimizer", "accumulator"))
    def apply_accumulated(cpu_model, optimizer, accumulator):
        grads = accumulator.get()
        norm = optax.global_norm(jax.tree.map(lambda x: x.astype(jnp.float32), grads))
        optimizer.update(cpu_model, grads)
        accumulator.reset()
        return norm

    @functools.partial(nnx.jit, static_argnames=("weighted",),
                       donate_argnames=("cpu_model", "optimizer"))
    def apply_direct(cpu_model, optimizer, grads, denom, weighted):
        # Unweighted depth-one gradients must retain their native dtype.
        if weighted:
            grads = jax.tree.map(lambda x: x / denom, grads)
        norm = optax.global_norm(jax.tree.map(lambda x: x.astype(jnp.float32), grads))
        optimizer.update(cpu_model, grads)
        return norm

    def step(inputs, is_update_step):
        started = time.monotonic()
        logging.warning("HOST_BACKWARD before cache_entries=%s model_graph_hash=%s input_tree=%s device_bytes=%s",
                        backward.jitted_fn._cache_size(), graph_fingerprint(trainer.model),
                        jax.tree.structure(inputs),
                        [d.memory_stats().get('bytes_in_use') if d.memory_stats() else None for d in jax.local_devices()])
        loss, aux, device_grads, denom, weighted = backward(trainer.model, inputs)
        # A generator keeps the last leaf out of this frame; a normal for loop
        # would retain that TPU gradient even after deleting device_grads.
        if any(value.sharding != expected for value, expected in
               zip(jax.tree.leaves(device_grads), jax.tree.leaves(grad_shardings))):
            raise RuntimeError("Backward output gradient sharding differs from actor parameters")
        grads = to_cpu(device_grads)
        del device_grads
        logging.warning("HOST_BACKWARD gradients_on_cpu cache_entries=%s device_bytes=%s",
                        backward.jitted_fn._cache_size(),
                        [d.memory_stats().get('bytes_in_use') if d.memory_stats() else None for d in jax.local_devices()])
        denom = to_cpu(denom)
        with jax.transfer_guard("allow"):
            update = bool(np.asarray(is_update_step))
            weighted = bool(np.asarray(weighted))
        with jax.default_device(next(iter(cpu.device_set))):
            if not fast:
                accumulate(trainer.grad_accumulator, grads, denom)
                jax.block_until_ready(nnx.state(trainer.grad_accumulator))
                del grads
            if fast and not update:
                raise ValueError("Depth-one host optimizer requires an update step")
            if update:
                graph, original = nnx.split(trainer.model)
                # CPU optimizer uses the original Optax transform, preserving
                # global clipping across the entire unique logical parameter tree.
                cpu_model = nnx.merge(graph, to_cpu(original))
                norm = (apply_direct(cpu_model, trainer.optimizer, grads,
                                     denom, weighted)
                        if fast else apply_accumulated(cpu_model, trainer.optimizer,
                                                       trainer.grad_accumulator))
                jax.block_until_ready((norm, nnx.state(trainer.optimizer), nnx.state(cpu_model)))
                updated = nnx.state(cpu_model, wrt)
                targets = nnx.state(trainer.model, wrt)
                def restore(value, old):
                    with jax.transfer_guard("allow"):
                        new = jax.device_put(value, old.sharding)
                        new.block_until_ready()
                        return new
                nnx.update(trainer.model, jax.tree.map(restore, updated, targets))
                del original, cpu_model, updated, targets
            else:
                norm = jnp.asarray(0., jnp.float32)
        assert_cpu(nnx.state(trainer.optimizer))
        assert_cpu(nnx.state(trainer.grad_accumulator))
        logging.warning("HOST_OPTIMIZER microbatch_complete update=%s optimizer_step=%s elapsed_seconds=%.3f",
                        update, int(np.asarray(trainer.optimizer.step[...])), time.monotonic() - started)
        return loss, aux, norm

    # PeftTrainer.train inspects partial.func.jitted_fn before its first batch.
    # Expose the real accelerator backward cache; the orchestrator is not jitted.
    step.jitted_fn = backward.jitted_fn
    trainer._jitted_train_step_fn = functools.partial(step)
    trainer._jitted_eval_step_fn = functools.partial(nnx.jit(trainer.create_eval_step_fn()), trainer.model)
    return trainer._jitted_train_step_fn, trainer._jitted_eval_step_fn
