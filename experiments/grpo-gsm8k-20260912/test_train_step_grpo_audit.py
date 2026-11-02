"""Runtime GRPO objective + pinned host train-step audit; toy log-probs, CPU only."""
import ast
import types
from pathlib import Path
from unittest import mock
import os
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
import flax
import optax
import pytest
from test_host_offload import cores, make_trainer, compare, ROOT

AUDIT = ROOT / 'train-step-audit-20260916'

def extract(path, names, env):
    nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    for n in nodes: n.decorator_list=[]
    exec('from __future__ import annotations\n'+ast.unparse(ast.Module(body=nodes,type_ignores=[])),env)

@flax.struct.dataclass
class Example:
    prompt_ids: object
    completion_ids: object
    completion_mask: object
    advantages: object
    old_per_token_logps: object
    ref_per_token_logps: object

def objective(utils):
    common=types.SimpleNamespace()
    env=dict(jnp=jnp,jax=jax,utils=utils)
    extract(AUDIT/'rl__common.py', ['aggregate_loss','reduced_loss_agg','compute_kl_divergence'],env)
    common.__dict__.update({k:env[k] for k in ['aggregate_loss','reduced_loss_agg','compute_kl_divergence']})
    def compute(graph,state,**kwargs):
        assert kwargs['stop_gradient'] is False
        m=nnx.merge(graph,state)
        logps=m.weight[...].astype(jnp.float32)*kwargs['completion_tokens']+m.bias[...].astype(jnp.float32)-3
        return logps,jnp.ones_like(logps)
    common.compute_per_token_logps=compute
    env=dict(jnp=jnp,jax=jax,nnx=nnx,common=common,sft_utils=utils)
    extract(AUDIT/'algo_core.py',['grpo_loss_fn','masked_mean'],env)
    cfg=types.SimpleNamespace(beta=.05,epsilon=.2,loss_algo='grpo',loss_agg_mode='sequence-mean-token-mean',temperature=.9,kl_loss_mode='kl',kl_clamp_value=None)
    return lambda model,train_example: env['grpo_loss_fn'](model,train_example,cfg,0,1)

@pytest.mark.parametrize('dtype',[jnp.float32,jnp.bfloat16])
def test_grpo_32_microbatches(cores,dtype):
    original,modified,utils=cores
    ref,sharding=make_trainer(original,False,32,dtype,True,utils)
    got,_=make_trainer(modified,True,32,dtype,True,utils)
    fn=objective(utils)
    for t in (ref,got): t.loss_fn=fn; t._has_aux=True
    refstep=nnx.jit(ref._train_step)
    with mock.patch.dict(os.environ,GEMMA_GRPO_HOST_OPTIMIZER='1'):
        hoststep,_=got.jit_train_and_eval_step()
    initial=np.array(got.model.weight[...])
    for i in range(32):
        lengths=(np.arange(16)+i)%9 # includes empty rows and unequal lengths
        mask=(np.arange(8)[None,:]<lengths[:,None]).astype(np.float32)
        tokens=np.full((16,8),.8+i*.01,np.float32)
        old=np.array(ref.model.weight[...],dtype=np.float32)*tokens+np.array(ref.model.bias[...],dtype=np.float32)-3
        old+=np.linspace(-.4,.4,16)[:,None] # both clipped and unclipped ratios
        ex=Example(jnp.zeros((16,1)),jax.device_put(tokens,sharding),jax.device_put(mask,sharding),jnp.linspace(-1,1,16),jax.device_put(old,sharding),jax.device_put(old-.1,sharding))
        inputs={'train_example':ex}
        # Independent clipped objective and derivative, including non-empty-row denominator.
        def independent(m):
            p=m.weight[...].astype(jnp.float32)*ex.completion_ids+m.bias[...].astype(jnp.float32)-3
            ratio=jnp.exp(jnp.clip(p-ex.old_per_token_logps,-20,20))
            adv=ex.advantages[:,None]
            token=jnp.maximum(-adv*ratio,-adv*jnp.clip(ratio,.8,1.2))+.05*(p-ex.ref_per_token_logps)
            return jnp.sum(jnp.sum(token*ex.completion_mask,axis=1)/jnp.maximum(ex.completion_mask.sum(1),1))
        a,ga=nnx.value_and_grad(lambda m:fn(m,ex).primary_loss.unreduced_sum)(ref.model)
        b,gb=nnx.value_and_grad(independent)(ref.model)
        np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-6)
        compare(ga,gb,dtype)
        assert float(fn(ref.model,ex).primary_loss.denominator)==sum(lengths>0)
        want=refstep(ref.model,ref.optimizer,ref.grad_accumulator,inputs,jnp.array(i==31))
        actual=hoststep(inputs,is_update_step=jnp.array(i==31))
        compare(want,actual,dtype)
        compare(nnx.state(ref.model),nnx.state(got.model),dtype)
        compare(nnx.state(ref.optimizer),nnx.state(got.optimizer),dtype)
        compare(nnx.state(ref.grad_accumulator),nnx.state(got.grad_accumulator),dtype)
        assert int(got.optimizer.step[...])==int(i==31)
        if i<31: np.testing.assert_array_equal(initial,np.array(got.model.weight[...]))
        assert got.model.weight[...].sharding==sharding
    assert np.any(initial != np.array(got.model.weight[...]))
    assert float(got.grad_accumulator.denom[...])==0

def test_configured_optimizer_precision():
    env=dict(optax=optax)
    extract(Path('/home/rebecca/maxtext-pinned-cc79eb8/src/maxtext/trainers/post_train/rl/utils_rl.py'),['get_optimizer'],env)
    cfg=types.SimpleNamespace(learning_rate_schedule_steps=1,steps=1,train_steps=1,learning_rate=5e-7,warmup_steps_fraction=.03,gradient_clipping_threshold=1.,adam_b1=.9,adam_b2=.99,adam_weight_decay=0.)
    tx=env['get_optimizer'](cfg)
    p={'w':jnp.array([1.,.1,.01,.001,.0001,0.],jnp.bfloat16)}
    updates,state=tx.update({'w':jnp.full((6,),.1,jnp.bfloat16)},tx.init(p),p)
    out=optax.apply_updates(p,updates)
    assert float(state.hyperparams['learning_rate'])>0
    assert np.all(np.array(updates['w'])!=0)
    assert np.all(np.array(out['w'][:4])==np.array(p['w'][:4]))
    assert np.all(np.array(out['w'][4:])!=np.array(p['w'][4:]))
    print('BF16 precision probe:',np.array(p['w']),np.array(updates['w']),np.array(out['w']))
