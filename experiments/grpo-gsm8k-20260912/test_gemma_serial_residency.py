import enum,threading,time,contextlib
from types import SimpleNamespace as NS
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
import pytest
import gemma_serial_residency as s


def test_physical_membership_not_mesh_equality():
    ds=np.asarray(jax.devices());a=jax.sharding.Mesh(ds.reshape(4,2),('fsdp','tp'))
    b=jax.sharding.Mesh(ds[::-1].reshape(2,4),('model','expert'))
    assert a!=b and not s.disjoint_devices(a,b)
    assert s.disjoint_devices(jax.sharding.Mesh(ds[:4],('x',)),jax.sharding.Mesh(ds[4:],('x',)))
    assert not s.disjoint_devices(jax.sharding.Mesh(ds[:5],('x',)),jax.sharding.Mesh(ds[4:],('x',)))


def test_residency_roundtrip_and_alias_protection():
    ds=np.asarray(jax.devices());mesh=jax.sharding.Mesh(ds[::-1],('tp',))
    sh=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec('tp'))
    shared=jax.device_put(np.arange(32,dtype=np.float32),sh)
    separate=jax.device_put(np.arange(32,dtype=np.float32)+100,sh)
    actor=nnx.Dict(w=nnx.Param(shared))
    model=nnx.Dict(w=nnx.Param(shared),v=nnx.Param(separate))
    runner=NS(state=nnx.state(model),model=model,drafter=None)
    runner.state_leaves=tuple(jax.tree.leaves(runner.state));events=[]
    sampler=NS(_model_runner=runner,llm=NS(reset_prefix_cache=lambda:events.append('reset'),collective_rpc=events.append))
    r=s.Residency(sampler,actor);r.suspend()
    assert not shared.is_deleted() and separate.is_deleted()
    assert all(a.sharding.memory_kind=='pinned_host' for a in runner.state_leaves)
    assert all(a.sharding.memory_kind=='pinned_host' for a in jax.tree.leaves(nnx.state(model)))
    assert events==['reset','delete_kv_cache']
    r.restore()
    assert all(a.sharding==sh for a in runner.state_leaves)
    np.testing.assert_array_equal(np.asarray(runner.state['w'][...]),np.arange(32))
    np.testing.assert_array_equal(np.asarray(runner.state['v'][...]),np.arange(32)+100)
    assert all(not a.is_deleted() for a in runner.state_leaves)


def test_serial_boundary_suppresses_sync_until_update_done(tmp_path,monkeypatch):
    class Role(enum.Enum):ACTOR=1;ROLLOUT=2
    events=[];mesh=jax.sharding.Mesh(np.asarray(jax.devices()),('x',))
    class Engine:
        def __init__(self):
            self.cluster_config=NS(role_to_mesh={Role.ACTOR:mesh,Role.ROLLOUT:mesh})
            self.actor_trainer=NS(model=None);self.rollout=NS(_sampler=None)
            self._backbone_sharing_map={Role.ACTOR:[Role.ROLLOUT]}
        def _update_models_sharing_weights(self,p,r):events.extend(self._backbone_sharing_map[r])
        def _maybe_load_model_from_cpu(self,model,role):events.append('actor_load')
        def _maybe_offload_model_to_cpu(self,model,role):events.append('actor_offload')
        def update_actor(self,*a,**kw):
            self._maybe_load_model_from_cpu(self.actor_trainer.model,Role.ACTOR)
            self._update_models_sharing_weights(None,Role.ACTOR);events.append('backward')
            self._maybe_offload_model_to_cpu(self.actor_trainer.model,Role.ACTOR)
        def sync_weights(self):events.append('real_sync')
        def generate(self):events.append('generate')
    class Learner:
        def __init__(self,engine):self.rl_engine=engine
        def _prepare_data(self):events.append('prepare')
    class FakeResidency:
        def __init__(self,*a):pass
        def suspend(self):events.append('suspend');return 123
        def restore(self):events.append('restore')
    monkeypatch.setattr(s,'Residency',FakeResidency)
    s.install(NS(RLEngine=Engine,Role=Role),NS(RLLearner=Learner),tmp_path)
    e=Engine();l=Learner(e);assert not l.can_enable_async_rollout
    l._prepare_data();e.update_actor();e.update_actor()
    assert events==['prepare','suspend','actor_load','backward','backward']
    with pytest.raises(RuntimeError,match='during actor'):e.generate()
    assert e._backbone_sharing_map[Role.ACTOR]==[Role.ROLLOUT]
    e.sync_weights();e.generate()
    assert events[-4:]==['actor_offload','restore','real_sync','generate']
    assert events.count('actor_load')==1 and events.count('actor_offload')==1
    # Producer barrier actually blocks the update while preparation is active.
    e._serial_prepared.clear();done=threading.Event()
    t=threading.Thread(target=lambda:(e.update_actor(),done.set()));t.start()
    assert not done.wait(.05)
    e._serial_prepared.set();t.join(5);assert done.is_set()
