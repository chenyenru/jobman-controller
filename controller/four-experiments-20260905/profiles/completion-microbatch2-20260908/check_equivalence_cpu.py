"""CPU-only microbatch regression using exact pinned production functions.

The actor is deliberately tiny. This checks loss/gradient/AdamW semantics,
not Qwen vision kernels, TPU numerics, throughput, or HBM consumption.
"""
from __future__ import annotations
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import ast
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import types
from collections.abc import Callable, Sequence
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

SOURCE = Path('/home/rebecca/controller/four-experiments-20260905/geo3k-profile-source')
OUT = Path(__file__).resolve().parent
PINS = {}


def source_module(name, path, definitions, assignments=(), extra=None):
    raw = path.read_bytes()
    PINS[str(path.relative_to(SOURCE))] = hashlib.sha256(raw).hexdigest()
    tree = ast.parse(raw, str(path))
    chosen = [n for n in tree.body if
              isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in definitions or
              isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in assignments for t in n.targets)]
    found = {n.name for n in chosen if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    if found != set(definitions):
        raise RuntimeError(f'Missing pinned functions: {set(definitions)-found}')
    module = types.ModuleType(name)
    sys.modules[name] = module
    module.__dict__.update(jax=jax, jnp=jnp, np=np, nnx=nnx, optax=optax,
                           dataclasses=dataclasses, Callable=Callable, Sequence=Sequence, Any=Any,
                           model_lib=types.SimpleNamespace(Qwen3VL=object))
    if extra:
        module.__dict__.update(extra)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    code = ast.fix_missing_locations(ast.Module(body=[future]+chosen, type_ignores=[]))
    exec(compile(code, str(path), 'exec'), module.__dict__)
    return module

common = source_module('micro2_pinned_tunix_common', SOURCE/'vendor/tunix/tunix/rl/common.py',
                       {'aggregate_loss', '_check_get_norm', 'compute_kl_divergence'})
training = source_module('micro2_pinned_training', SOURCE/'qwen3vl/grpo/training.py',
    {'CoreGRPOConfig', 'grpo_objective', 'completion_microbatch_loss_scales',
     'grpo_loss_fn', 'selected_token_logps', '_completion_grad_step_impl',
     '_completion_grad_accumulate_step_impl', '_apply_completion_grads_impl'},
    {'completion_grad_accumulate_step', 'apply_completion_grads'},
    {'tunix_common':common, 'SUPPORTED_LOSS_AGG_MODES':frozenset({
        'token-mean','sequence-mean-token-mean','sequence-mean-token-sum-norm','sequence-mean-token-scale'})})


class TinyActor(nnx.Module):
    def __init__(self):
        rng = np.random.default_rng(410)
        self.embedding = nnx.Param(jnp.asarray(rng.normal(0,.15,(19,8)),jnp.float32))
        self.output = nnx.Param(jnp.asarray(rng.normal(0,.15,(8,19)),jnp.float32))
        self.image = nnx.Param(jnp.asarray(rng.normal(0,.15,(3,8)),jnp.float32))

    def __call__(self, input_tokens, positions, pixel_values, vision_grid,
                 cache=None, padding_mask=None):
        hidden = self.embedding[input_tokens] + (pixel_values @ self.image[...])[:,None,:]
        return jnp.tanh(hidden) @ self.output[...], None


def leaves_host(value):
    return [np.asarray(v).copy() for v in jax.tree.leaves(value)]


def difference(left, right):
    if len(left) != len(right) or any(a.shape != b.shape for a,b in zip(left,right)):
        raise AssertionError('Tree leaf shapes changed')
    a = np.concatenate([v.astype(np.float64).ravel() for v in left])
    b = np.concatenate([v.astype(np.float64).ravel() for v in right])
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return {'max_abs':float(np.max(np.abs(a-b), initial=0)),
            'relative_l2':float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30))}


def fixture(count):
    rng = np.random.default_rng(20260908+count)
    tokens = rng.integers(0,19,(count,12),dtype=np.int32)
    masks = np.zeros((count,12),np.float32)
    for i in range(count):
        masks[i, 2:2+(i%10)] = 1  # Unequal lengths, including all-masked rows.
    advantages = rng.normal(size=count).astype(np.float32)
    advantages[::7] = 0
    return dict(input_tokens=tokens, positions=np.broadcast_to(np.arange(12),(count,12)),
                pixel_values=rng.normal(size=(count,3)).astype(np.float32),
                vision_grid=None, padding_mask=np.ones_like(tokens,dtype=bool),
                completion_mask=masks, advantages=advantages)


def evaluate(microbatch, batch, mode):
    model = TinyActor()
    optimizer = nnx.Optimizer(model, optax.adamw(learning_rate=1e-6, weight_decay=.01), wrt=nnx.Param)
    # Nonzero Adam history, with the same initial parameters for both candidates.
    for _ in range(28):
        grads = jax.tree.map(lambda x:jnp.full_like(x,.03), nnx.state(model,nnx.Param))
        optimizer.update(model, grads)
    count = len(batch['advantages'])
    initial = leaves_host(nnx.state(model, nnx.Param))
    logits, _ = model(**{k:jnp.asarray(v) if v is not None else None for k,v in batch.items()
                         if k not in {'completion_mask','advantages'}})
    current = np.asarray(training.selected_token_logps(logits[:,:-1,:], jnp.asarray(batch['input_tokens'][:,1:])))
    # Exercise PPO clipping and KL with fixed identical sampled/reference values.
    deltas = np.resize(np.array([-.35,.32,.03,-.04],np.float32), current.shape)
    old, ref = current+deltas, current+np.float32(.07)
    ranges = [(i,min(i+microbatch,count)) for i in range(0,count,microbatch)]
    scales = training.completion_microbatch_loss_scales(
        [batch['completion_mask'][lo:hi,1:] for lo,hi in ranges],mode)
    accumulated = None
    loss = jnp.float32(0)
    for (lo,hi), scale in zip(ranges,scales):
        kwargs={k:jnp.asarray(v[lo:hi]) if v is not None else None for k,v in batch.items()}
        part, _, accumulated = training.completion_grad_accumulate_step(
            model, accumulated, loss_scale=jnp.float32(scale), **kwargs,
            old_per_token_logps=jnp.asarray(old[lo:hi]), ref_per_token_logps=jnp.asarray(ref[lo:hi]),
            clip_eps_low=.2,clip_eps_high=.28,clip_ratio_c=3.,kl_coeff=.01,
            loss_agg_mode=mode,log_metrics=True)
        loss = loss + part*jnp.float32(scale)
    # Snapshot before the donated accumulator is no longer needed.
    gradients = leaves_host(accumulated)
    training.apply_completion_grads(model,optimizer,accumulated)
    params = leaves_host(nnx.state(model,nnx.Param))
    optstate = leaves_host(nnx.state(optimizer))
    assert int(optimizer.step[...]) == 29
    return {'loss':float(loss), 'gradients':gradients, 'params':params, 'optimizer':optstate,
            'update':[a-b for a,b in zip(params,initial)], 'gradient_calls':len(ranges)}


def main():
    assert jax.default_backend() == 'cpu'
    report={'scope':'CPU regression with tiny actor; exact production GRPO/accumulation/AdamW functions',
            'tpu_test_run':False,'production_changed':False,'cases':[],
            'versions':{'jax':jax.__version__,'flax':__import__('flax').__version__,
                        'numpy':np.__version__,'optax':optax.__version__}}
    cases=[(7,mode) for mode in ('sequence-mean-token-mean','token-mean','sequence-mean-token-sum-norm','sequence-mean-token-scale')]
    cases.append((640,'sequence-mean-token-mean'))
    for count, mode in cases:
        batch=fixture(count)
        one,two=evaluate(1,batch,mode),evaluate(2,batch,mode)
        loss_error=abs(one['loss']-two['loss'])
        assert loss_error <= 2e-6, (count,mode,'loss',loss_error)
        metrics={key:difference(one[key],two[key]) for key in ('gradients','params','optimizer','update')}
        # These tolerances apply only to this small FP32 CPU regression.
        assert metrics['gradients']['relative_l2'] <= 2e-5, metrics
        for key in ('params','optimizer'):
            assert metrics[key]['max_abs'] <= 2e-6, (key,metrics)
        row=dict(completions=count,loss_mode=mode,loss_abs_error=loss_error,
                 calls_micro1=one['gradient_calls'],calls_micro2=two['gradient_calls'],metrics=metrics)
        report['cases'].append(row)
        print(json.dumps(row,sort_keys=True),flush=True)
    report['source_sha256']=PINS
    report['status']='PASSED_CPU_REGRESSION_ONLY'
    (OUT/'cpu-equivalence-report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(report['status'])

if __name__=='__main__':
    main()
