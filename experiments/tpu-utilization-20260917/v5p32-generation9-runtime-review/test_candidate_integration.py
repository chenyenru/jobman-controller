import contextlib,dataclasses,sys,types,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import jax
from jax.sharding import Mesh
import gemma_smoke_parity_candidate as candidate

class Integration(unittest.TestCase):
 def test_generation_contract_and_failed_parity_cleanup(self):
  for corrupt in [False,True]:
   with self.subTest(corrupt=corrupt),tempfile.TemporaryDirectory() as tmp:
    @dataclasses.dataclass
    class Config:
     return_logprobs:bool=False
     rollout_vllm_logprobs_mode:str='processed_logprobs'
    class Rollout:
     def __init__(self,rollout_actor,tokenizer,mesh,rollout_config,maxtext_config,cache_config_or_size=None):
      self._sampler=types.SimpleNamespace(config=types.SimpleNamespace(return_logprobs=False,_processed_engine_kwargs={'logprobs_mode':rollout_config.rollout_vllm_logprobs_mode}))
     def pad_id(self):return 0
     def eos_id(self):return 1
    mesh=Mesh(np.array(jax.devices()[:1]),('fsdp',))
    class Engine:
     def __init__(self):
      self.rollout=Rollout(None,None,None,Config(),None);self.cluster_config=types.SimpleNamespace(training_config=types.SimpleNamespace(data_sharding_axis=('fsdp',None)))
     def _get_mesh_and_logical_axis_rules_cm(self,role):return contextlib.nullcontext((mesh,None))
     def generate(self,prompts,*args,**kwargs):
      assert self.rollout._sampler.config.return_logprobs
      self.rollout.output=types.SimpleNamespace(tokens=[[7,1]]*16,logprobs=[[-1.,-1.]]*16,left_padded_prompt_tokens=np.arange(16*256,dtype=np.int32).reshape(16,256));return self.rollout.output
     def get_actor_per_token_logps(self,**kw):
      assert kw['prompt_tokens'].shape==(16,256) and kw['completion_tokens'].shape==(16,1024)
      np.testing.assert_array_equal(np.asarray(kw['prompt_tokens']),np.arange(16*256,dtype=np.int32).reshape(16,256))
      assert kw['temperature']==1.0 and kw['micro_batch_size']==16
      return jax.numpy.full((16,1024),-9. if corrupt else -1.)
     def sync_weights(self):pass
     def close(self):pass
    mod=types.ModuleType('maxtext.integration.vllm');mod.maxtext_vllm_rollout=types.SimpleNamespace(MaxTextVllmRollout=Rollout)
    with patch.dict(sys.modules,{'maxtext.integration.vllm':mod}):
     candidate.install(types.SimpleNamespace(RLEngine=Engine,Role=types.SimpleNamespace(ACTOR='actor')),Path(tmp));e=Engine()
     if corrupt:
      with self.assertRaisesRegex(ValueError,'parity failed'):e.generate(['p']*16)
     else:e.generate(['p']*16)
     assert e.rollout.output.logprobs is None
     assert not e.rollout._sampler.config.return_logprobs
     assert not (Path(tmp)/'smoke-result.json').exists()
if __name__=='__main__':unittest.main()
