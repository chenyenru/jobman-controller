"""Saved microbatches through the pinned real train loop and host numerical core."""
import ast,contextlib,dataclasses,logging,time,types
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from unittest import mock
import os
from test_host_offload import cores,make_trainer,ROOT
import gemma_update_capture as capture

@dataclasses.dataclass
class Batch:
    x:object
    y:object
    mask:object

class Noop:
    def __getattr__(self,name):return lambda *a,**kw:None
    @contextlib.contextmanager
    def span(self,*a,**kw):yield self


def test_saved_batches_real_train_loop(cores,tmp_path):
    _,modified,utils=cores
    trainer,sharding=make_trainer(modified,True,32,jnp.float32,True,utils)
    initial=np.array(trainer.model.weight[...])
    batches=[Batch(np.full((16,8),1+i*.01,np.float32),np.full((16,8),-.3,np.float32),np.ones((16,8),np.float32)) for i in range(32)]
    identity={'required_microbatches':32,'checkpoint':'toy-step-zero'}
    capture.save_chunk(tmp_path,batches[:16],identity)
    capture.save_chunk(tmp_path,batches[16:],identity)
    restored=capture.load_complete(tmp_path,identity,Batch)
    # Use the actual train loop; stub only telemetry, dataset sharding and checkpoint IO.
    source=ROOT/'host-offload-validation/upstream/tunix/sft/peft_trainer.py'
    cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='PeftTrainer')
    train=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='train')
    log=Noop();log.INFO=logging.INFO
    env=dict(modified.__dict__,logging=log,time=time,
        sharding_utils=types.SimpleNamespace(shard_input=lambda x,*a:jax.tree.map(lambda v:jax.device_put(v,sharding),x)),
        perf_constants=types.SimpleNamespace(STEP='step',ROLE='role',MICRO_BATCH='micro',MINI_BATCH='mini',PEFT_TRAIN='train'))
    exec('from __future__ import annotations\n'+ast.unparse(train),env)
    trainer._jit_cache=set();trainer._pbar=None;trainer._train_steps=trainer._iter_steps=0
    trainer.config.max_steps=None
    trainer.is_managed_externally=True;trainer.training_hooks=trainer.data_hooks=None
    trainer._prof=trainer._throttler=trainer._perf_tracer=trainer._perf_tracer_v2=Noop()
    trainer._buffered_train_metrics=[]
    trainer._prepare_inputs=lambda x:x
    trainer.custom_checkpoint_metadata=lambda:{}
    trainer._buffer_metrics=lambda old,**kw:old
    trainer._post_process_train_step=lambda aux:None
    trainer._write_train_metrics=lambda:None
    saves=[];trainer.checkpoint_manager=types.SimpleNamespace(save=lambda step,*a,**kw:saves.append(step))
    with mock.patch.dict(os.environ,GEMMA_GRPO_HOST_OPTIMIZER='1'):
        step,_=trainer.jit_train_and_eval_step()
        seen=[]
        def observe(inputs,is_update_step):
            out=step(inputs,is_update_step)
            seen.append((bool(is_update_step),int(trainer.optimizer.step[...])))
            if len(seen)<32:np.testing.assert_array_equal(initial,np.array(trainer.model.weight[...]))
            return out
        observe.func=step.func
        trainer.jit_train_and_eval_step=lambda *a,**kw:(observe,None)
        env['train'](trainer,[dataclasses.asdict(b) for b in restored])
    assert seen==[(False,0)]*31+[(True,1)]
    assert trainer._iter_steps==32 and trainer._train_steps==1 and saves==[1]
    assert float(trainer.grad_accumulator.denom[...])==0
    assert np.any(initial!=np.array(trainer.model.weight[...]))
