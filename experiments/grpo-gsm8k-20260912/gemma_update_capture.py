"""Worker-local step-zero smoke inputs; pickle-free, atomic, exact-context replay."""
import dataclasses
import functools
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def context(audit):
    audit=Path(audit)
    config=json.loads((audit/'resolved-trainer.json').read_text())
    import inspect
    from tunix.sft import peft_trainer
    from tunix.rl import algo_core,common
    return dict(schema=1,checkpoint=config['load_parameters_path'],
                config_sha256=digest(audit/'resolved-trainer.json'),
                sources={m.__name__:digest(inspect.getfile(m)) for m in (peft_trainer,algo_core,common)},
                host_adapter_sha256=digest(Path(__file__).with_name('host_offload.py')),
                required_microbatches=config['batch_size']//config['train_micro_batch_size'],scope='step-zero-update-diagnostic')


def save_chunk(root, examples, identity):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    # One producer thread, monotonically numbered immutable chunks.
    index=len(list(root.glob('chunk-*.json')))
    stem=f'chunk-{index:04d}'
    arrays={};records=[]
    import jax
    for i,ex in enumerate(examples):
        fields={}
        for f in dataclasses.fields(ex):
            value=getattr(ex,f.name)
            if value is None or isinstance(value,(bool,int,float,str)):
                fields[f.name]={'scalar':value};continue
            if isinstance(value,jax.Array) and not value.is_fully_addressable:
                from jax.experimental import multihost_utils
                value=multihost_utils.process_allgather(value,tiled=True)
            with jax.transfer_guard('allow'):
                a=np.asarray(jax.device_get(value))
            if a.dtype.hasobject:raise ValueError('Object arrays are not replayable')
            name=f'b{i}_{f.name}'
            dtype=str(a.dtype)
            arrays[name]=a.view(np.uint16) if dtype=='bfloat16' else a
            fields[f.name]={'array':name,'dtype':dtype}
        records.append(fields)
    if not records:return
    with tempfile.NamedTemporaryFile(dir=root,suffix='.npz',delete=False) as f:
        temporary=Path(f.name);np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
    target=root/(stem+'.npz');os.replace(temporary,target)
    manifest=dict(identity=identity,records=records,payload_sha256=digest(target))
    temporary=root/(stem+'.json.tmp');temporary.write_text(json.dumps(manifest,sort_keys=True)+'\n')
    with temporary.open('rb') as f:os.fsync(f.fileno())
    os.replace(temporary,root/(stem+'.json'))
    print(f'GEMMA_UPDATE_INPUTS_SAVED path={target} microbatches={len(records)}',flush=True)


def load_complete(root,identity,example_type):
    root=Path(root);result=[]
    paths=sorted(root.glob('chunk-*.json'))
    for i,path in enumerate(paths):
        if path.name!=f'chunk-{i:04d}.json':raise ValueError('Capture sequence has a gap')
        manifest=json.loads(path.read_text())
        if manifest['identity']!=identity:raise ValueError('Replay checkpoint/config/code mismatch')
        payload=path.with_suffix('.npz')
        if digest(payload)!=manifest['payload_sha256']:raise ValueError('Replay payload checksum mismatch')
        with np.load(payload,allow_pickle=False) as arrays:
            for fields in manifest['records']:
                kwargs={}
                for name,field in fields.items():
                    if 'scalar' in field:kwargs[name]=field['scalar'];continue
                    a=arrays[field['array']]
                    if field['dtype']=='bfloat16':
                        import ml_dtypes
                        a=a.view(ml_dtypes.bfloat16)
                    if str(a.dtype)!=field['dtype']:raise ValueError('Replay dtype mismatch')
                    kwargs[name]=a
                result.append(example_type(**kwargs))
    if len(result)!=identity['required_microbatches']:
        raise ValueError(f'Incomplete update capture: {len(result)} microbatches')
    return result


def replay_update(engine,root,current_audit):
    """Explicit diagnostic API after identical step-zero model/engine setup.

    Does not claim end-to-end smoke success or perform rollout/parity checks.
    """
    from tunix.rl.grpo.grpo_learner import TrainExample
    trainer=engine.actor_trainer
    if int(trainer.optimizer.step[...])!=0 or trainer.iter_steps!=0:
        raise ValueError('Replay requires freshly initialized step-zero trainer')
    if float(trainer.grad_accumulator.denom[...])!=0:
        raise ValueError('Replay requires an empty accumulator')
    if trainer.config.gradient_accumulation_steps!=32:
        raise ValueError('Replay accumulation topology changed')
    identity=context(current_audit)
    examples=load_complete(root,identity,TrainExample)
    for ex in examples:engine.update_actor([ex],None)
    if int(trainer.optimizer.step[...])!=1:raise ValueError('Replay did not complete exactly one update')
    print('GEMMA_UPDATE_REPLAY_COMPLETE optimizer_step=1 diagnostic_only=true',flush=True)


def install(learner_cls,audit):
    original=learner_cls._process_accumulated_batches
    @functools.wraps(original)
    def captured(self,*args,**kwargs):
        examples=original(self,*args,**kwargs)
        mode=kwargs.get('mode')
        if examples and getattr(mode,'name',None)=='TRAIN':
            if int(self.rl_engine.actor_trainer.optimizer.step[...])!=0:
                raise ValueError('Capture is scoped to step-zero smoke')
            save_chunk(Path(audit)/'update-inputs',examples,context(audit))
        return examples
    learner_cls._process_accumulated_batches=captured
