"""Separate native distributed accumulation and optimizer JIT lifetimes.

2026-10-22 (pt98k RLVR, 8192 tokens on v6e): the first accumulation microstep on a v6e-32 failed to load
('jit_accumulate' needed 19.56G, 16.51G free) with the fp32 Adam moments (6.33G/chip) resident. Layouts with
offload_optimizer_for_accumulate move the optimizer state to pinned host memory before the first microstep of each
update and back to its device shardings right before the optimizer step: same values, same programs, two transfers per
update. Only transfers touch the host copy (an XLA program over host-offloaded arrays aborts a single-slice process);
tunix reads the optimizer only on update steps (learning-rate log, checkpoint), after it is back on device.
"""
import functools,json,os
import jax
import jax.numpy as jnp
import optax
import numpy as np
from flax import nnx

def _device_bytes():
    stats=[d.memory_stats() or {} for d in jax.local_devices()]
    return max(int(s.get('bytes_in_use',0)) for s in stats) if stats else 0

def move_optimizer(trainer,shardings,kind):
    """Optimizer state to pinned host (kind='pinned_host') or back to its captured device shardings ('device')."""
    import gc,time
    from memory_kind_transfer import move_memory_kind
    started=time.time();before=_device_bytes()
    state=nnx.state(trainer.optimizer)
    jax.block_until_ready(state)
    if kind=='pinned_host':   # budget local shards against host RAM, as the inference-weight offload does (Fable review #5)
        from pathlib import Path
        required=sum(s.data.size*s.data.dtype.itemsize for a in jax.tree.leaves(state) if isinstance(a,jax.Array) for s in a.addressable_shards)
        available=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
        if required>available*.8:raise RuntimeError(f'Insufficient host RAM for the optimizer offload: {required} of {available} bytes')
    targets=jax.tree.map(lambda s:s.with_memory_kind('pinned_host') if kind=='pinned_host' else s,shardings)
    moved=jax.tree.map(move_memory_kind,state,targets)
    jax.block_until_ready(moved)
    nnx.update(trainer.optimizer,moved)
    del state,moved
    gc.collect()
    kinds={a.sharding.memory_kind for a in jax.tree.leaves(nnx.state(trainer.optimizer)) if isinstance(a,jax.Array)}
    if kinds!={jax.tree.leaves(targets)[0].memory_kind}:raise RuntimeError(f'optimizer state not moved to {kind}: {kinds}')
    return dict(kind=kind,seconds=round(time.time()-started,2),device_bytes_before=before,device_bytes_after=_device_bytes())

def ensure_optimizer_on_device(trainer):
    """At the end of every global step (the entry wraps RLEngine.sync_weights): tunix calls update_actor once per
    microbatch, so the optimizer legitimately stays on host between those calls and is back on device after the update
    step; should a global step ever end without one, bring it back before the residency swap, weight sync and the next
    rollout (Fable offload review #3, follow-up 2). A no-op after a normal update step."""
    if getattr(trainer,'_grpo_optimizer_on_host',False):
        print('GRPO_OPTIMIZER_OFFLOAD_RECOVERED '+json.dumps(move_optimizer(trainer,trainer._grpo_optimizer_shardings,'device')),flush=True)
        trainer._grpo_optimizer_on_host=False

def train_and_eval(trainer,skip_jit=False,cache_nnx_graph=False):
    from tunix.sft import peft_trainer,utils
    if skip_jit or trainer._lora_enabled or trainer.config.max_seq_token_per_tpu is not None:
        raise ValueError('Split step supports the pinned full-model, unpacked JIT recipe only')
    import layouts
    expected=layouts.grad_accumulation(layouts.current())
    if trainer.config.get_with_default('gradient_accumulation_steps',1)!=expected:
        raise ValueError(f'Expected {expected} microbatches (effective batch32)')
    if trainer.create_train_step_fn().__func__ is not peft_trainer.PeftTrainer._train_step:
        raise ValueError('Unexpected custom training step')
    if trainer._jitted_train_step_fn is not None:
        return trainer._jitted_train_step_fn,trainer._jitted_eval_step_fn
    trainer._shard_optimizer(peft_trainer.pxla.thread_resources.env.physical_mesh)
    assert_precision(trainer)
    model_shardings=jax.tree.map(lambda a:a.sharding,nnx.state(trainer.model))
    optimizer_shardings=jax.tree.map(lambda a:a.sharding,nnx.state(trainer.optimizer))
    accumulator_shardings=jax.tree.map(lambda a:a.sharding,nnx.state(trainer.grad_accumulator))
    def preserve_shardings(obj,shardings):
        nnx.update(obj,jax.tree.map(jax.lax.with_sharding_constraint,nnx.state(obj),shardings))

    @functools.partial(nnx.jit,donate_argnames=('grad_accumulator',))
    def accumulate(model,grad_accumulator,inputs):
        inputs=trainer.gen_model_input_fn(inputs)
        @functools.wraps(trainer.loss_fn)
        def diff_fn(model,*args,**kwargs):
            out=trainer.loss_fn(model,*args,**kwargs)
            if isinstance(out,utils.LossOutput):return out.primary_loss.unreduced_sum,out
            if trainer._has_aux:return out[0],out[1]
            return out,None
        (loss,aux),grads=nnx.value_and_grad(diff_fn,argnums=0,has_aux=True)(model,**inputs)
        if isinstance(aux,utils.LossOutput):
            loss=aux.primary_loss.compute()
            grad_accumulator.add(grads,denom=aux.primary_loss.denominator)
            aux=aux.aux_metrics
        else:
            grad_accumulator.add(grads,denom=jnp.asarray(1.0,dtype=jnp.float32))
        return loss,aux

    @functools.partial(nnx.jit,donate_argnames=('optimizer','grad_accumulator'))
    def apply_updates(model,optimizer,grad_accumulator):
        grads=grad_accumulator.get()
        norm=optax.global_norm(jax.tree_util.tree_map(lambda x:x.astype(jnp.float32),grads))
        optimizer.update(model,grads)
        grad_accumulator.reset()
        # Zero resets must remain partitioned rather than becoming replicated.
        preserve_shardings(model,model_shardings)
        preserve_shardings(optimizer,optimizer_shardings)
        preserve_shardings(grad_accumulator,accumulator_shardings)
        return norm

    offload=bool(layouts.current().get('offload_optimizer_for_accumulate'))
    trainer._grpo_optimizer_shardings=optimizer_shardings
    def step(inputs,is_update_step):
        with jax.transfer_guard('allow'):update=bool(is_update_step)
        if offload and not getattr(trainer,'_grpo_optimizer_on_host',False):
            print('GRPO_OPTIMIZER_OFFLOAD '+json.dumps(move_optimizer(trainer,optimizer_shardings,'pinned_host')),flush=True)
            trainer._grpo_optimizer_on_host=True
        loss,aux=accumulate(trainer.model,trainer.grad_accumulator,inputs)
        # Explicit barrier bounds backward temporary lifetime before Optax runs.
        jax.block_until_ready((loss,nnx.state(trainer.grad_accumulator)))
        if update:
            if offload:
                print('GRPO_OPTIMIZER_OFFLOAD '+json.dumps(move_optimizer(trainer,optimizer_shardings,'device')),flush=True)
                trainer._grpo_optimizer_on_host=False
            norm=apply_updates(trainer.model,trainer.optimizer,trainer.grad_accumulator)
            jax.block_until_ready((norm,nnx.state(trainer.model),nnx.state(trainer.optimizer)))
            print('GRPO_SPLIT_OPTIMIZER_UPDATE_COMPLETE',flush=True)
        else:norm=jax.make_array_from_callback((),loss.sharding,lambda index:np.asarray(0.0,dtype=np.float32))
        return loss,aux,norm
    step.jitted_fn=accumulate.jitted_fn
    trainer._jitted_train_step_fn=functools.partial(step)
    trainer._jitted_eval_step_fn=functools.partial(nnx.jit(trainer.create_eval_step_fn()),trainer.model)
    return trainer._jitted_train_step_fn,trainer._jitted_eval_step_fn

def assert_precision(trainer):
    """Config strings do not prove the restored state's dtype (2026-10-01 fp32 restart): census the
    actual floating leaves of the params, Adam moments and accumulator once, before the first step,
    record it beside the other audit files and refuse to train on bf16 master weights."""
    import collections,json,pathlib
    def census(tree):
        c=collections.Counter()
        for leaf in jax.tree.leaves(tree):
            d=getattr(leaf,'dtype',None)
            if d is not None and jnp.issubdtype(d,jnp.floating):c[str(d)]+=1
        return dict(c)
    # Floating optimizer leaves are exactly Adam's mu/nu (count is int32; no weight decay state).
    report=dict(params=census(nnx.state(trainer.model,nnx.Param)),optimizer_moments=census(nnx.state(trainer.optimizer)),
                grad_accumulator=census(nnx.state(trainer.grad_accumulator)))
    print('GRPO_PRECISION_CENSUS '+json.dumps(report),flush=True)
    audit=os.environ.get('GRPO_AUDIT_DIR')
    if audit:pathlib.Path(audit).mkdir(parents=True,exist_ok=True);(pathlib.Path(audit)/'resolved-precision.json').write_text(json.dumps(report,indent=2)+'\n')
    for part in ('params','optimizer_moments','grad_accumulator'):
        if set(report[part])!={'float32'}:
            raise ValueError(f'fp32 master-weight run but {part} dtypes are {report[part]}')

def install():
    if not (__import__('layouts').current() and os.environ.get('GEMMA_GRPO_HOST_OPTIMIZER')=='0'):
        raise RuntimeError('Split step is scoped to native distributed Gemma v6e16 production')
    from tunix.sft import peft_trainer
    peft_trainer.PeftTrainer.jit_train_and_eval_step=train_and_eval
