import types
import numpy as np
import pytest
from gemma_smoke_parity import comparison,inputs,BATCH,TOKENS,COMPLETION_LENGTH


def test_mask_ignores_padding_but_catches_real_corruption():
    a=np.array([[-1.,-2.,np.nan]]);b=np.array([[-1.01,-2.,100.]])
    assert comparison(a,b,[[1,1,0]])['passed']
    b[0,0]=-20.;assert not comparison(a,b,[[1,1,0]])['passed']
    with pytest.raises(ValueError,match='Nonfinite'):comparison(a,b,[[1,1,1]])


def test_completion_only_alignment_and_first_eos():
    out=types.SimpleNamespace(tokens=[[7,106,42]]*BATCH,logprobs=[[-1.,-2.,-3.]]*BATCH)
    t,p,m=inputs(out,0,1)
    assert t.shape==(BATCH,COMPLETION_LENGTH) and m.sum()==BATCH*2
    assert np.all(t[:,0]==7) and np.all(t[:,1]==106) and np.all(t[:,2:]==0)
    assert np.all(p[:,1]==-2)

@pytest.mark.parametrize('problem',['empty','missing','misaligned','small'])
def test_incomplete_evidence_fails_closed(problem):
    out=types.SimpleNamespace(tokens=[[7]]*BATCH,logprobs=[[-1.]]*BATCH)
    if problem=='empty':out.tokens=[[]]*BATCH;out.logprobs=[[]]*BATCH
    if problem=='missing':out.logprobs=None
    if problem=='misaligned':out.logprobs=[[]]*BATCH
    if problem=='small':out.tokens=out.tokens[:-1]
    with pytest.raises(ValueError):inputs(out,0,1)


@pytest.mark.parametrize("failure", [None,"no_generation","no_update","no_sync","stale_sync","sync_failure","post_parity"])
@pytest.mark.parametrize("scoring_micro_batch", [8,16])
def test_sampler_contract_and_probe_before_close(monkeypatch,tmp_path,scoring_micro_batch,failure):
    import dataclasses,sys,jax
    from gemma_smoke_parity import install
    @dataclasses.dataclass
    class Config:
        return_logprobs:bool=False
        rollout_vllm_logprobs_mode:str='processed_logprobs'
    class Rollout:
        def __init__(self,rollout_actor,tokenizer,mesh,rollout_config,maxtext_config,cache_config_or_size=None):
            self._sampler=types.SimpleNamespace(config=types.SimpleNamespace(return_logprobs=False,_processed_engine_kwargs={'logprobs_mode':rollout_config.rollout_vllm_logprobs_mode}))
        def pad_id(self):return 0
        def eos_id(self):return 1
    module=types.ModuleType('maxtext.integration.vllm');module.maxtext_vllm_rollout=types.SimpleNamespace(MaxTextVllmRollout=Rollout)
    monkeypatch.setitem(sys.modules,'maxtext.integration.vllm',module)
    class Engine:
        def __init__(self):
            self.rollout=Rollout(rollout_actor=None,tokenizer=None,mesh=None,rollout_config=Config(),maxtext_config=None)
            self.actor_trainer=types.SimpleNamespace(optimizer=types.SimpleNamespace(step=np.array(1)));self.calls=0;self.closed=False;self.global_steps=0
        def generate(self,prompts,**kwargs):
            assert not self.closed and self.rollout._sampler.config.return_logprobs
            self.calls+=1
            out=types.SimpleNamespace(tokens=[[7,1]]*BATCH,logprobs=[[-1.,-1.]]*BATCH,left_padded_prompt_tokens=np.zeros((BATCH,256),np.int32))
            self.rollout.output=out;return out
        def get_actor_per_token_logps(self,**kwargs):
            assert kwargs['temperature']==1 and kwargs['micro_batch_size']==scoring_micro_batch
            assert kwargs['completion_tokens'].shape==(16,1024)
            return jax.numpy.full((BATCH,COMPLETION_LENGTH),-20. if failure=='post_parity' and self.calls==2 else -1.)
        def sync_weights(self):
            if failure=='sync_failure':raise RuntimeError('sync failed')
            self.global_steps+=1
        def close(self):self.closed=True
    install(types.SimpleNamespace(RLEngine=Engine),tmp_path,scoring_micro_batch=scoring_micro_batch)
    engine=Engine()
    if failure=='no_generation':
        with pytest.raises(RuntimeError,match='No generation'):engine.close()
        assert engine.closed and not (tmp_path/'smoke-result.json').exists()
        return
    out=engine.generate(['prompt']*BATCH,micro_batch_size=BATCH)
    assert out.logprobs is None and engine.rollout.output.logprobs is None
    assert not engine.rollout._sampler.config.return_logprobs
    if failure=='no_update':engine.actor_trainer.optimizer.step=np.array(0)
    if failure=='sync_failure':
        with pytest.raises(RuntimeError,match='sync failed'):engine.sync_weights()
    elif failure!='no_sync':engine.sync_weights()
    if failure=='stale_sync':engine.global_steps+=1
    if failure is not None:
        with pytest.raises((RuntimeError,ValueError)):engine.close()
        assert engine.closed and not (tmp_path/'smoke-result.json').exists()
        assert not engine.rollout._sampler.config.return_logprobs
        if self_output:=getattr(engine.rollout,'output',None):assert self_output.logprobs is None
        return
    engine.close();assert engine.closed and engine.global_steps==1
    assert len((tmp_path/'logprob-parity.jsonl').read_text().splitlines())==2


def test_late_completion_corruption_is_not_hidden_by_prefix_probe():
    out=types.SimpleNamespace(tokens=[[7]*1024]*BATCH,logprobs=[[-1.]*1024]*BATCH)
    _,logps,mask=inputs(out,0,1)
    actor=logps.copy();actor[:,1000]=-20.
    assert mask[:,1000].all() and not comparison(actor,logps,mask)['passed']
