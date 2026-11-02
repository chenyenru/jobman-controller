"""Pinned actor reload -> sharing map -> sampler -> strict transfer; CPU toy."""
import ast
import enum
import logging
import operator
import re
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import pytest
import gemma_safe_transfer as transfer
import gemma_direct_sync_guard as guard
import gemma_rollout_ownership as ownership

@pytest.fixture(autouse=True)
def existing_runtime_metadata():
    with nnx.use_eager_sharding(False):
        yield


ROOT=Path(__file__).parent
SOURCES=ROOT/'transfer-eval-audit-20260916'


def extract(path,names,scope,cls=None):
    tree=ast.parse(path.read_text())
    body=tree.body if cls is None else next(n.body for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    nodes=[n for n in body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec('from __future__ import annotations\n'+ast.unparse(ast.Module(body=nodes,type_ignores=[])),scope)


class Role(enum.Enum):
    ACTOR=1
    ROLLOUT=2
    REFERENCE=3


def lifecycle():
    scope=dict(jax=jax,nnx=nnx,logging=logging,operator=operator,Role=Role,
               jnp=jnp,re=re,flatten_dict=flatten_dict,unflatten_dict=unflatten_dict)
    extract(SOURCES/'tunix__rl__utils.py',['put_params_on_memory_kind'],scope)
    scope['rl_utils']=SimpleNamespace(put_params_on_memory_kind=scope['put_params_on_memory_kind'])
    names=['_put_model_on_memory_kind','_update_models_sharing_weights','_maybe_load_model_from_cpu']
    extract(ROOT/'host-offload-validation/upstream/tunix/rl/rl_cluster.py',names,scope,'RLEngine')
    Engine=type('PinnedReload',(),{n:scope[n] for n in names})
    Engine._maybe_load_model_from_cpu=ownership.skip_external_model(Engine._maybe_load_model_from_cpu)
    scope['utils']=SimpleNamespace(transfer_state_directly=transfer.transfer)
    scope['reshard']=SimpleNamespace(reshard_pytree=jax.device_put)
    extract(SOURCES/'tunix__generate__vllm_sampler.py',['update_params'],scope,'VllmSampler')
    parent=scope['update_params']
    source=Path('/home/rebecca/maxtext-pinned-cc79eb8/src/maxtext/integration/vllm/maxtext_vllm_rollout.py')
    extract(source,['_find_scanned_layer_idx','unroll_gemma_scanned_weights','validate_direct_sync_layer_coverage'],scope)
    wrapped=guard.wrap_update(parent,parent,scope['unroll_gemma_scanned_weights'],scope['validate_direct_sync_layer_coverage'])
    Sampler=type('PinnedSampler',(),{'update_params':wrapped})
    return Engine,Sampler


@pytest.mark.parametrize('reversed_order',[False,True])
def test_actor_reload_and_shared_sync(reversed_order,monkeypatch):
    Engine,Sampler=lifecycle()
    devices=np.asarray(jax.devices('cpu'))
    assert len(devices)==8
    actor_mesh=jax.sharding.Mesh(devices.reshape(4,2),('fsdp','tensor'))
    rollout_mesh=jax.sharding.Mesh((devices[::-1] if reversed_order else devices).reshape(1,1,1,4,2,1,1),
                                  ('data','attn_dp','attn_dp_expert','expert','model','dcp','pcp'))
    P=jax.sharding.PartitionSpec
    actor_sharding=jax.sharding.NamedSharding(actor_mesh,P('fsdp','tensor',None),memory_kind='pinned_host')
    rollout_sharding=jax.sharding.NamedSharding(rollout_mesh,P(None,('expert','model'),None))
    mapped=(('fsdp','fsdp_transpose','context','expert'),('tensor','tensor_sequence','autoregressive'),None)
    src={};dst={};expected={}
    for offset,projection in enumerate(('key','value')):
        key=('decoder','layers_11','self_attention',projection,'kernel')
        data=((np.arange(2816*2*512,dtype=np.int32).reshape(2816,2,512)%97)+offset*100).astype(np.float32)
        expected[key]=data
        src[key]=nnx.Param(jax.device_put(data,actor_sharding))
        dst[key]=nnx.Param(jax.device_put(np.zeros((2816,8,512),np.float32),rollout_sharding),sharding_names=mapped)
    # Real alias into the actor tree: deleting old target buffers must not delete it.
    norm_key=('norm',)
    shared=jax.device_put(np.arange(8,dtype=np.float32),jax.sharding.NamedSharding(actor_mesh,P('fsdp'),memory_kind='pinned_host'))
    src[norm_key]=nnx.Param(shared);dst[norm_key]=nnx.Param(shared)
    def modules(tree):
        return nnx.Dict({k:modules(v) if isinstance(v,dict) else v for k,v in tree.items()})
    model=modules(unflatten_dict(src))
    destination=nnx.State({'model':unflatten_dict(dst)})
    old_targets=[v[...] for k,v in dst.items() if k!=norm_key]
    originals=[v[...] for v in src.values()]
    sampler=Sampler();sampler._direct_maxtext_sync=True;sampler.to_hf_key_mappings={}
    sampler.config=SimpleNamespace(additional_config={'maxtext_config':{'model_name':'gemma4-26b'}},reshard_chunk_size=420)
    sampler.transformer_state=destination;sampler._driver=None
    events=[]
    sampler.llm=SimpleNamespace(reset_prefix_cache=lambda:events.append('reset'),collective_rpc=lambda name:events.append(name))
    sampler._model_runner=SimpleNamespace(state=destination,state_leaves=())
    engine=Engine();engine.cluster_config=SimpleNamespace(offload_to_cpu=True)
    engine._backbone_sharing_map={Role.ACTOR:[Role.ROLLOUT]}
    aliases=[]
    def sync(params):
        # Model a tied rollout leaf aliasing the CURRENT actor buffer at sync.
        current=params['norm'][...]
        destination['model']['norm'].set_value(current)
        aliases.append(current)
        sampler.update_params(params)
    engine.rollout=SimpleNamespace(update_params=sync)
    # Negative control: reproduce the original failure in the full call chain.
    with monkeypatch.context() as patch:
        patch.setattr(transfer,'mapped_gemma_global_kv',lambda *a:False)
        with pytest.raises(ValueError,match='Unapproved parameter shape change'):
            engine._maybe_load_model_from_cpu(model,Role.ACTOR)
    assert all(not a.is_deleted() for a in originals+old_targets)
    # Return actor to pinned_host, then execute the fixed lifecycle.
    engine._put_model_on_memory_kind(model,'pinned_host')
    events.clear()
    engine._maybe_load_model_from_cpu(model,Role.ACTOR)
    actor=flatten_dict(nnx.to_pure_dict(nnx.state(model)))
    result=flatten_dict(nnx.to_pure_dict(destination))
    for key,data in expected.items():
        np.testing.assert_array_equal(np.asarray(actor[key]),data)
        assert actor[key].sharding==actor_sharding.with_memory_kind('device')
        got=result[('model',)+key]
        np.testing.assert_array_equal(np.asarray(got),np.repeat(data,4,axis=1))
        assert got.sharding==rollout_sharding
    np.testing.assert_array_equal(np.asarray(actor[norm_key]),np.arange(8))
    np.testing.assert_array_equal(np.asarray(result[('model',)+norm_key]),np.arange(8))
    assert all(not a.is_deleted() for a in aliases)
    assert all(a.is_deleted() for a in old_targets)
    assert events==['reset','delete_kv_cache','reinitialize_kv_cache']
    assert len(sampler._model_runner.state_leaves)==3
    assert all(not a.is_deleted() for a in sampler._model_runner.state_leaves)
    # Adam update followed by a second sync: stale first-sync weights must fail.
    import optax
    params=nnx.state(model,nnx.Param)
    optimizer=optax.adam(.125)
    grads=jax.tree.map(lambda x:jnp.ones_like(x),params)
    updates,_=optimizer.update(grads,optimizer.init(params),params)
    nnx.update(model,optax.apply_updates(params,updates))
    prior=[result[('model',)+key] for key in expected]
    before=np.asarray(prior[0]).copy()
    events.clear()
    engine._put_model_on_memory_kind(model,'pinned_host')
    engine._maybe_load_model_from_cpu(model,Role.ACTOR)
    actor=flatten_dict(nnx.to_pure_dict(nnx.state(model)))
    result=flatten_dict(nnx.to_pure_dict(destination))
    for key in expected:
        actual=np.asarray(actor[key]);inference=np.asarray(result[('model',)+key])
        np.testing.assert_array_equal(inference,np.repeat(actual,4,axis=1))
        # Small deterministic projection consumes the synced weights.
        x=np.linspace(-.1,.2,8,dtype=np.float32)
        actor_forward=np.einsum('e,ehd->hd',x,actual[:8,:,:4])
        rollout_forward=np.einsum('e,ehd->hd',x,inference[:8,:,:4])
        np.testing.assert_allclose(rollout_forward,np.repeat(actor_forward,4,axis=0),atol=1e-5)
    assert not np.array_equal(before,np.asarray(result[('model',)+next(iter(expected))]))
    assert all(a.is_deleted() for a in prior)
    assert all(not a.is_deleted() for a in jax.tree.leaves(nnx.state(model)))
    assert all(not a.is_deleted() for a in sampler._model_runner.state_leaves)
    assert events==['reset','delete_kv_cache','reinitialize_kv_cache']
