import dataclasses,json,sys,types
import numpy as np
import pytest
import gemma_staged_smoke as staged

@dataclasses.dataclass
class Example:
    x:object

@pytest.mark.parametrize("workers",[1,8])
def test_staged_prepare_probe_and_cache(tmp_path,monkeypatch,workers):
    import contextlib
    monkeypatch.setenv('GEMMA_V6E8_SMOKE','1')
    monkeypatch.setenv('GEMMA_V6E32_SMOKE','1' if workers==8 else '0')
    mod=types.ModuleType('tunix.rl.grpo.grpo_learner');mod.TrainExample=Example
    monkeypatch.setitem(sys.modules,mod.__name__,mod)
    identity={'checkpoint':'same','required_microbatches':32}
    monkeypatch.setattr(staged,'reusable_identity',lambda audit:dict(identity))
    events=[]
    class Engine:
        def __init__(self):self.actor_trainer=types.SimpleNamespace(optimizer=types.SimpleNamespace(step=np.array(0)),model=None,iter_steps=0)
        def _get_mesh_and_logical_axis_rules_cm(self,role):return contextlib.nullcontext()
        def _maybe_load_model_from_cpu(self,*a):events.append('load')
        def _maybe_offload_model_to_cpu(self,*a):events.append('offload')
        def generate(self,prompts,**kw):events.append(('probe',len(prompts),kw['max_generation_steps']))
        def update_actor(self,*a,**kw):self.actor_trainer.iter_steps+=1
    class Learner:
        def __init__(self):self.rl_engine=Engine()
        def _process_accumulated_batches(self,batches,sizes,mode):events.append('expensive');return [Example(np.array([i])) for i in range(len(sizes))]
    import jax
    with monkeypatch.context() as patch:
        patch.setattr(jax,'process_count',lambda:(_ for _ in ()).throw(AssertionError('JAX queried before setup')))
        staged.install(types.SimpleNamespace(RLEngine=Engine,Role=types.SimpleNamespace(ACTOR='actor')),types.SimpleNamespace(RLLearner=Learner),tmp_path,tmp_path)
    if workers==8:
        from jax.experimental import multihost_utils
        monkeypatch.setattr(jax,'process_count',lambda:8)
        monkeypatch.setattr(multihost_utils,'process_allgather',lambda a,**kw:np.stack([a]*8))
    batches=[{'prompts':['test'],'answer':['2']}]*16;sizes=[8]*16;mode=types.SimpleNamespace(name='TRAIN')
    a=Learner();first=a._process_accumulated_batches(batches,sizes,mode)
    b=Learner();second=b._process_accumulated_batches(batches,sizes,mode)
    assert events.count('expensive')==1 and events.count(('probe',16,8))==2
    assert len(second)==16
    for x,y in zip(first,second):np.testing.assert_array_equal(x.x,y.x)
    b.rl_engine.update_actor(None,None)
    records=[json.loads(x) for x in (tmp_path/'stages.jsonl').read_text().splitlines()]
    assert any(r['phase']=='prepared_batch_reused' for r in records)
    assert records[-1]['microbatch']==1
    assert staged.batch_key(identity,batches,sizes)!=staged.batch_key(identity,[{'prompts':['changed']}],sizes)


def test_identity_only_normalizes_run_locations(tmp_path,monkeypatch):
    monkeypatch.setattr(staged.capture,'context',lambda _:dict(checkpoint='same',config_sha256='old',required_microbatches=32))
    p=tmp_path/'resolved-trainer.json'
    p.write_text(json.dumps(dict(run_name='one',learning_rate=.1)))
    first=staged.reusable_identity(tmp_path)
    p.write_text(json.dumps(dict(run_name='two',learning_rate=.1)))
    assert first==staged.reusable_identity(tmp_path)
    p.write_text(json.dumps(dict(run_name='two',learning_rate=.2)))
    assert first!=staged.reusable_identity(tmp_path)


def test_multihost_cache_consensus():
    keys=np.tile(np.arange(32,dtype=np.uint8),(8,1))
    staged.validate_collective_cache(keys,np.ones(8,dtype=np.int32))
    staged.validate_collective_cache(keys,np.zeros(8,dtype=np.int32))
    with pytest.raises(ValueError,match='Incomplete multihost'):
        staged.validate_collective_cache(keys,[1,1,1,1,1,1,1,0])
    keys[-1,0]=99
    with pytest.raises(ValueError,match='identity differs'):
        staged.validate_collective_cache(keys,np.ones(8,dtype=np.int32))

def test_legacy_chunk_reuse_after_host_optimizer_fix_preserves_input_guards(tmp_path):
    old={'checkpoint':'same','host_adapter_sha256':'old-host-code','sources':{'scoring':'unchanged'},'required_microbatches':1}
    new={k:v for k,v in old.items() if k!='host_adapter_sha256'}
    batches=[{'prompts':['original']}];sizes=[8]
    root=tmp_path/staged.batch_key(old,batches,sizes)
    staged.capture.save_chunk(root,[Example(np.array([1,2,3]))],old)
    found=staged.legacy_prepared_chunk(tmp_path,new,batches,sizes)
    assert found==(root,old)
    loaded=staged.capture.load_complete(*found,Example)
    np.testing.assert_array_equal(loaded[0].x,[1,2,3])
    assert staged.legacy_prepared_chunk(tmp_path,new,[{'prompts':['changed']}],sizes) is None
    assert staged.legacy_prepared_chunk(tmp_path,{**new,'sources':{'scoring':'changed'}},batches,sizes) is None
    assert staged.legacy_prepared_chunk(tmp_path,{**new,'checkpoint':'different'},batches,sizes) is None


def test_prepared_identity_ignores_only_host_optimizer_source(tmp_path,monkeypatch):
    (tmp_path/'resolved-trainer.json').write_text(json.dumps({'learning_rate':.1}))
    source={'checkpoint':'same','host_adapter_sha256':'old','sources':{'scoring':'same'}}
    monkeypatch.setattr(staged.capture,'context',lambda _:dict(source))
    before=staged.reusable_identity(tmp_path)
    source['host_adapter_sha256']='fixed-backward'
    assert staged.reusable_identity(tmp_path)==before
    source['sources']={'scoring':'changed'}
    assert staged.reusable_identity(tmp_path)!=before
