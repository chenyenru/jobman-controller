"""CPU-only tests of promotion gates; numerical parity is measured on TPU."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np

class BatchGateTest(unittest.TestCase):
    def exercise(self,corruption):
        runtime=types.ModuleType('runtime')
        runtime.resolve_actor_vision_padding_targets=lambda shapes,**kw:[tuple(shapes[0,0])]
        calls=[]
        runtime.generate_in_chunks=lambda *args: calls.append(args) or 'production'
        grpo=types.ModuleType('qwen3vl.grpo');grpo.runtime=runtime
        modules={'qwen3vl':types.ModuleType('qwen3vl'),'qwen3vl.grpo':grpo,
                 'wandb':types.SimpleNamespace(run=None)}
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,modules),patch.dict(os.environ,{'GEO3K_SHARED':tmp}):
            spec=importlib.util.spec_from_file_location('tuning',Path(__file__).with_name('rollout_tuning.py'))
            tuning=importlib.util.module_from_spec(spec);spec.loader.exec_module(tuning)
            class Rollout:
                _forced_vision_length=8192;_forced_vision_windows=9;_forced_vision_hw=8192
                _active_vision_padding_target=None
                @property
                def vision_hard_caps(self):return (self._forced_vision_length,self._forced_vision_windows,self._forced_vision_hw)
                def measure_vision_shape(self,images):return (len(images)*512,len(images)+1,len(images)*512)
                def set_vision_padding_target(self,target):self._active_vision_padding_target=target
                def generate(self,prompts,images,rollout_config,row_seeds):
                    assert rollout_config.max_tokens_to_generate==128
                    assert len(images)==len(prompts)==len(row_seeds)
                    tokens=[np.asarray([seed]) for seed in row_seeds]
                    logps=[np.asarray([-1.0]) for _ in prompts]
                    if len(prompts)>8:
                        if corruption=='tokens':tokens=tokens[::-1]
                        if corruption=='logps':logps=[x+0.02 for x in logps]
                        if corruption=='nonfinite':logps=[x*np.nan for x in logps]
                    return types.SimpleNamespace(tokens=tokens,left_padded_prompt_tokens=np.asarray([[p] for p in prompts]),
                                                 terminated=[False]*len(prompts),logprobs=logps)
            counter=iter(range(1000))
            with patch.object(tuning.time,'perf_counter',side_effect=lambda:next(counter)):
                tuning.install()
                config=types.SimpleNamespace(max_tokens_to_generate=2048,return_logprobs=True,seed=6)
                rollout=Rollout()
                result=runtime.generate_in_chunks(rollout,list(range(2560)),list(range(2560)),config,320,6,object())
                self.assertEqual(result,'production')
                self.assertEqual(config.max_tokens_to_generate,2048)
                self.assertEqual(config.seed,6)
                self.assertEqual(calls[0][1],list(range(2560)))
                selected=32 if corruption is None else 8
                self.assertEqual(calls[0][4],2560//selected)
                self.assertEqual(rollout.vision_hard_caps,(selected*1024,selected+1,selected*1024))
    def test_faster_equivalent_batch_selected(self):self.exercise(None)
    def test_reordered_tokens_rejected(self):self.exercise('tokens')
    def test_changed_probabilities_rejected(self):self.exercise('logps')
    def test_nonfinite_probabilities_rejected(self):self.exercise('nonfinite')

if __name__=='__main__':unittest.main()
