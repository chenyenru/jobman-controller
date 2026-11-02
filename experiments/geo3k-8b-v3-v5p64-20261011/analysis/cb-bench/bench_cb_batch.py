"""Decode ms/step at slot counts B in {16,32,64,96,128,160,192,256} for the continuous-batching design (cb-sim).
Production rollout layout (fsdp4 per host, cache 5120, prompt 1024, T=1, per-row seeds, shared_cond KV write), source/.
B-row states are built from 64-row production prefills (B=128 prefill alone OOMs) by per-array concatenation/slicing,
then the compiled decode loop runs a cold segment (compile) and a warm segment of N steps (impossible stop id).
usage: bench_cb_batch.py 16,32,64,96,128,160,192,256 [N]
"""
import copy,gc,json,logging,os,sys,time
logging.basicConfig(level=logging.WARNING)
from pathlib import Path
R=Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
import jax,jax.numpy as jnp,numpy as np
from qwen3vl.grpo import data,runtime
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib,params as params_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.utils import load_processor
from tunix.rl.rollout import base_rollout
import dataclasses
BS=[x for x in sys.argv[1].split(',')];N=int(sys.argv[2]) if len(sys.argv)>2 else 512
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false','--set','runtime.run_id=qwen3vl-8b-geo3k-cb-bench'])
runtime.initialize_jax(rollout_engine='vanilla')
rank=jax.process_index()
log=lambda **kw:print('BENCH '+json.dumps(dict(rank=rank,at=round(time.time(),3),**kw)),flush=True)
assert model_lib.KV_WRITE_MODE=='shared_cond'
def mem():
    s=[d.memory_stats() or {} for d in jax.local_devices()]
    return dict(in_use_gib=round(max(x.get('bytes_in_use',0) for x in s)/2**30,2),peak_gib=round(max(x.get('peak_bytes_in_use',0) for x in s)/2**30,2))
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
mcfg=getattr(model_lib.ModelConfig,'qwen3vl_8b')();mcfg.decoder_attention_backend=CONFIG.decoder_attention_backend
rcfg=dataclasses.replace(mcfg,remat_config=model_lib.RematConfig.NONE)
G=CONFIG.num_generations
order=json.loads(Path('/home/rebecca/geo3k-8b-v5p64-20261009/train-order-240.json').read_text());ds=data._load_hf_dataset(CONFIG.dataset_id,'train')
NP=64//G;prompts=[];images=[]
for local in range(NP):
    row=data.PrepareGeo3K().map(dict(ds[order[rank*NP+local]]))
    p=data.apply_chat_template(processor,row['question'],CONFIG.system_prompt);prompts+=[p]*G;images+=[row['image']]*G
mesh=runtime.make_local_rollout_mesh(True)
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,rcfg,mesh=mesh,dtype=jnp.bfloat16)
rollout=qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(model=model,processor=processor,cache_config_or_size=CONFIG.rollout_cache_size,
    forced_vision_length=CONFIG.forced_vision_length,forced_vision_windows=CONFIG.forced_vision_windows,forced_vision_hw=CONFIG.forced_vision_hw)
S=rollout._sampler
cfg=base_rollout.RolloutConfig(max_tokens_to_generate=CONFIG.max_new_tokens if hasattr(CONFIG,'max_new_tokens') else 4096,
    max_prompt_length=CONFIG.rollout_prompt_len,temperature=CONFIG.temperature,top_p=CONFIG.top_p,top_k=CONFIG.top_k,eos_tokens=[-1],return_logprobs=True)
log(event='loaded',mem=mem(),max_new=cfg.max_tokens_to_generate)
def prefill(seed):
    c=copy.copy(cfg);c.seed=seed
    t=time.time();p=S._start_generation(**rollout._sampler_kwargs(prompts,c,images,rollout.row_seeds(seed,64),None))
    jax.block_until_ready(p['state'].token_buffer);return p['state'],p['eos_ids'],time.time()-t
_fns={}
def resize(states,B,raw=False):
    """B-row state from 64-row prefill states. Cache arrays: per-array jit keeping the cache's NamedSharding. Other
    (small) arrays stay uncommitted like a fresh prefill state, so the decode jit chooses their sharding (committing
    them replicated added ~28 ms/step in try1). raw=True: the first prefill state unchanged (B=64 control)."""
    if raw:return states[0]
    k=max(1,-(-B//64))
    def big(*xs):
        sh=xs[0].sharding;key=(B,k,sh,xs[0].ndim)
        if key not in _fns:
            _fns[key]=jax.jit((lambda a:a[:B]) if B<=64 else (lambda *a:jnp.concatenate(a,0)[:B]),out_shardings=sh)
        return _fns[key](xs[0]) if B<=64 else _fns[key](*xs[:k])
    def small(*xs):
        if xs[0] is None:return None
        host=[np.asarray(x) for x in xs[:k]]
        return jnp.asarray(np.concatenate(host,0)[:B])
    st=states[0]
    return st.replace(token_buffer=small(*[s.token_buffer for s in states]),token_valid_mask=small(*[s.token_valid_mask for s in states]),
        next_position=small(*[s.next_position for s in states]),cache=jax.tree.map(lambda *xs:big(*xs) if xs[0].ndim>=2 else small(*xs),*[s.cache for s in states]),
        done=small(*[s.done for s in states]),sampled_logprobs_buffer=small(*[s.sampled_logprobs_buffer for s in states]),seed=small(*[s.seed for s in states]))
if not hasattr(S,'_compiled_decode_until_fn'):S._compiled_decode_until_fn=jax.jit(S._decode_until_fn)
for Bspec in BS:
    shared='shared' in Bspec;raw='raw' in Bspec;B=int(''.join(c for c in Bspec if c.isdigit()))
    try:
        k=max(1,-(-B//64));states=[];pre=[]
        for i in range(k):
            st,eos,sec=prefill(100+i);states.append(st);pre.append(round(sec,2))
        state=resize(states,B,raw)
        if shared:state=state.replace(seed=jax.random.PRNGKey(0))
        del states,st;gc.collect()
        step0=int(state.decoding_step);times=[]
        for seg in range(3):
            bound=jnp.int32(step0+(seg+1)*N);t=time.time()
            state=S._compiled_decode_until_fn(S._flattened_model_state,state,eos,bound);jax.block_until_ready(state.token_buffer)
            times.append(time.time()-t)
        steps=int(state.decoding_step)-step0-2*N
        log(event='measured',batch=B,raw=raw,shared=shared,prefill_sec=pre,cold_sec=round(times[0],2),recompile_sec=round(times[1],2),warm_sec=round(times[2],3),warm_steps=steps,
            ms_per_step=round(1000*times[2]/steps,3),row_tok_per_s=round(B*steps/times[2],1),mem=mem())
        del state;gc.collect()
    except Exception as exc:
        log(event='failed',batch=B,error=f'{type(exc).__name__}: {exc}'[:1200],mem=mem());state=None;states=None;gc.collect()
log(event='done')
