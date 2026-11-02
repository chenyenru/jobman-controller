import dataclasses,json
import numpy as np
import pytest
import gemma_generation_cache as cache

@dataclasses.dataclass
class Output:
    text:object
    logits:object
    tokens:object
    left_padded_prompt_tokens:object
    logprobs:object

def output():
    return Output(['a','b'],None,[np.array([1,2],np.int32),np.array([3],np.int32)],
                  np.array([[0,4],[5,6]],np.int32),[np.array([-.2,-.3],np.float32),np.array([-.4],np.float32)])

def test_retry_after_scoring_failure_reuses_raw_rollout(tmp_path):
    calls=[];restored=[]
    def generate():calls.append(1);return output()
    identity={'checkpoint':'revision-a','prompts':['one','two'],'ordinal':0}
    with pytest.raises(RuntimeError,match='scoring bug'):
        cache.cached(tmp_path,identity,generate,Output)
        raise RuntimeError('scoring bug')
    result=cache.cached(tmp_path,identity,generate,Output,restored.append)
    assert calls==[1] and restored==[result]
    for a,b in zip(result.tokens,output().tokens):
        np.testing.assert_array_equal(a,b);assert a.dtype==b.dtype
    np.testing.assert_array_equal(result.logprobs[0],output().logprobs[0])
    assert not list(tmp_path.glob('*.tmp'))

@pytest.mark.parametrize('field,value',[('checkpoint','revision-b'),('prompts',['changed']),('ordinal',1)])
def test_changed_identity_never_reuses(tmp_path,field,value):
    calls=[]
    def generate():calls.append(1);return output()
    identity={'checkpoint':'revision-a','prompts':['one','two'],'ordinal':0}
    cache.cached(tmp_path,identity,generate,Output)
    cache.cached(tmp_path,{**identity,field:value},generate,Output)
    assert len(calls)==2

def test_corruption_is_not_silently_consumed(tmp_path):
    cache.cached(tmp_path,{'step':0},output,Output)
    path=next(tmp_path.glob('*.json'));record=json.loads(path.read_text())
    record['output']['tokens'][0][0]=999;path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='checksum'):
        cache.cached(tmp_path,{'step':0},output,Output)

def test_failed_generation_has_no_committed_entry(tmp_path):
    def broken():raise RuntimeError('generation failed')
    with pytest.raises(RuntimeError):cache.cached(tmp_path,{},broken,Output)
    assert not list(tmp_path.glob('*.json'))

def test_no_logprobs(tmp_path):
    value=output();value.logprobs=None
    cache.cached(tmp_path,{},lambda:value,Output)
    assert cache.cached(tmp_path,{},lambda:None,Output).logprobs is None

def test_engine_retry_restores_sampler_output_but_never_reuses_after_update(tmp_path,monkeypatch):
    import contextlib,sys,types
    monkeypatch.setitem(sys.modules,'jax',types.SimpleNamespace(
        transfer_guard=lambda _:contextlib.nullcontext(),process_count=lambda:1))
    monkeypatch.setitem(sys.modules,'tunix.rl.rollout.base_rollout',types.SimpleNamespace(RolloutOutput=Output))
    monkeypatch.setattr(cache,'identity',lambda audit,prompts,args,kwargs,ordinal:dict(prompts=prompts,ordinal=ordinal))
    def engine(step=0):return types.SimpleNamespace(actor_trainer=types.SimpleNamespace(
        optimizer=types.SimpleNamespace(step=np.asarray(step))),rollout=types.SimpleNamespace())
    calls=[]
    def generate(e,*args,**kwargs):
        calls.append(1);e.rollout.output='original sampler output';return output()
    first=engine();cache.run(first,generate,['one'],(),{},tmp_path,tmp_path)
    assert first.rollout.output=='original sampler output'
    second=engine();result=cache.run(second,generate,['one'],(),{},tmp_path,tmp_path)
    assert calls==[1]
    np.testing.assert_array_equal(second.rollout.output.padded_prompt_tokens,result.left_padded_prompt_tokens)
    cache.run(engine(1),generate,['one'],(),{},tmp_path,tmp_path)
    assert calls==[1,1]


def test_identity_excludes_run_labels_but_includes_sampling_and_model(tmp_path):
    p=tmp_path/'resolved-trainer.json';p.write_text(json.dumps({'run_name':'a','load_parameters_path':'checkpoint-0'}))
    q=tmp_path/'resolved-sampler.json';q.write_text(json.dumps({'temperature':.9,'seed':42,'run_name':'a','checkpoint_dir':'output-a'}))
    r=tmp_path/'runtime-provenance.json';r.write_text(json.dumps({'sources':{
        'maxtext.layers.gemma':{'sha256':'model-a'},'host_offload':{'sha256':'optimizer-a'}}}))
    first=cache.identity(tmp_path,['p'],(),{},0)
    p.write_text(json.dumps({'run_name':'b','load_parameters_path':'checkpoint-0'}))
    q.write_text(json.dumps({'temperature':.9,'seed':42,'run_name':'b','checkpoint_dir':'output-b'}))
    assert cache.identity(tmp_path,['p'],(),{},0)==first
    q.write_text(json.dumps({'temperature':.8,'seed':42}))
    assert cache.identity(tmp_path,['p'],(),{},0)!=first
