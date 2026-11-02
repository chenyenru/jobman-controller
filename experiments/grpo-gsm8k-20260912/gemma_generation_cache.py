"""Atomic raw rollout reuse for the single-host, step-zero fitting attempt.

A raw chunk is committed before parity, rewards or backward. This is deliberately
not a general on-policy cache: reuse is disabled after any optimizer progress.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import types
import numpy as np


def canonical(value):
    if isinstance(value, dict):return {str(k):canonical(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):return [canonical(v) for v in value]
    if hasattr(value, 'tolist'):return canonical(value.tolist())
    if hasattr(value, 'name'):return value.name
    if value is None or isinstance(value,(str,int,float,bool)):return value
    raise TypeError('Unsupported rollout cache identity: '+type(value).__name__)


def digest(data):return hashlib.sha256(data).hexdigest()
def encoded(value):return json.dumps(canonical(value),sort_keys=True,allow_nan=False).encode()


def identity(audit, prompts, args, kwargs, ordinal):
    audit=Path(audit)
    def normalized(name):
        config=json.loads((audit/name).read_text())
        for key in ('run_name','wandb_run_name','base_output_directory','checkpoint_dir','tensorboard_dir','metrics_dir'):
            config.pop(key,None)
        return config
    config=normalized('resolved-trainer.json')
    provenance=json.loads((audit/'runtime-provenance.json').read_text())
    prefixes=('maxtext.layers','maxtext.integration.vllm','tpu_inference','tunix.generate',
              'gemma_kernel_contract','gemma_safe_transfer','gemma_direct_sync_guard','memory_kind_transfer')
    sources={k:v['sha256'] for k,v in provenance['sources'].items() if k.startswith(prefixes)}
    return canonical(dict(schema=1,scope='single-host-step-zero',config=config,
        sampler=normalized('resolved-sampler.json'),sources=sources,
        prompts=prompts,args=args,kwargs=kwargs,ordinal=ordinal))


def pack(output):
    if output.logits is not None:raise ValueError('Full logits cache unsupported')
    return dict(text=output.text,tokens=[np.asarray(a).tolist() for a in output.tokens],
        left_padded_prompt_tokens=np.asarray(output.left_padded_prompt_tokens).tolist(),
        prompt_dtype=str(np.asarray(output.left_padded_prompt_tokens).dtype),
        token_dtypes=[str(np.asarray(a).dtype) for a in output.tokens],
        logprobs=None if output.logprobs is None else [np.asarray(a).tolist() for a in output.logprobs],
        logprob_dtypes=None if output.logprobs is None else [str(np.asarray(a).dtype) for a in output.logprobs])


def unpack(data, output_type):
    return output_type(text=data['text'],logits=None,
        tokens=[np.asarray(a,dtype=d) for a,d in zip(data['tokens'],data['token_dtypes'],strict=True)],
        left_padded_prompt_tokens=np.asarray(data['left_padded_prompt_tokens'],dtype=data['prompt_dtype']),
        logprobs=None if data['logprobs'] is None else [np.asarray(a,dtype=d) for a,d in zip(data['logprobs'],data['logprob_dtypes'],strict=True)])


def cached(root, key_identity, generate, output_type, on_reuse=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    key=digest(encoded(key_identity));target=root/(key+'.json')
    if target.exists():
        record=json.loads(target.read_text())
        if record['identity']!=key_identity or digest(encoded(record['output']))!=record['sha256']:
            raise ValueError('Raw generation cache identity/checksum mismatch: '+str(target))
        result=unpack(record['output'],output_type)
        if on_reuse is not None:on_reuse(result)
        print('GEMMA_GENERATIONS_REUSED path='+str(target),flush=True)
        return result
    result=generate();payload=pack(result)
    record=dict(identity=key_identity,output=payload,sha256=digest(encoded(payload)))
    # Readers see only a complete, fsynced commit. A failed write leaves no hit.
    with tempfile.NamedTemporaryFile(dir=root,prefix='.',suffix='.tmp',delete=False) as f:
        temporary=Path(f.name)
        try:f.write(encoded(record));f.flush();os.fsync(f.fileno())
        except BaseException:temporary.unlink(missing_ok=True);raise
    os.replace(temporary,target)
    fd=os.open(root,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    print('GEMMA_GENERATIONS_SAVED path='+str(target)+' completions='+str(len(result.text)),flush=True)
    return result


def run(engine, generate, prompts, args, kwargs, audit, root):
    import jax
    from tunix.rl.rollout.base_rollout import RolloutOutput
    with jax.transfer_guard('allow'):step=int(np.asarray(engine.actor_trainer.optimizer.step[...]))
    if jax.process_count()!=1 or step!=0:
        return generate(engine,prompts,*args,**kwargs)
    ordinal=getattr(engine,'_raw_generation_ordinal',0)
    key=identity(audit,prompts,args,kwargs,ordinal)
    def restore(result):
        # VllmRollout.get_per_token_logps and parity also read sampler output.
        engine.rollout.output=types.SimpleNamespace(text=result.text,tokens=result.tokens,
            padded_prompt_tokens=result.left_padded_prompt_tokens,logprobs=result.logprobs)
    result=cached(Path(root)/'step-zero-generation-cache',key,
                  lambda:generate(engine,prompts,*args,**kwargs),RolloutOutput,restore)
    engine._raw_generation_ordinal=ordinal+1
    return result
