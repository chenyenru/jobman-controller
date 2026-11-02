"""Decode step time vs rollout batch size, and the phased decode window, for the 8B Geo3K rollout
(dev-opt3 code = dev-opt2 + QWEN3VL_DECODE_WINDOW; QWEN3VL_KV_WRITE=shared_cond).

Production rollout layout on all eight hosts (fsdp4 per host, cache 5120, prompt 1024, T=1.0, real Geo3K train prompts
x 8 generations). Per batch size B: two chunks of B rows (the first compiles), max_new_tokens 1024 and an impossible stop
id, so every chunk decodes exactly 1,023 steps against the full 5,120-slot cache (per-step cost does not depend on the
cursor: attention always reads the whole cache). Decode time = decode_done - prefill_done of the warm chunk.
Answers: is decode cost proportional to batch (row compaction / continuous batching pays) or fixed (larger rollout
batch pays)? Variants are B:window:new_tokens (window 0 = off). Greedy check: 16 prompts x 2048 new tokens with window
0 vs 1024 (tokens + logprobs saved and compared on rank 0 of every host).
Writes only to logs/ and this directory. usage: bench_decode_batch.py 64:0:1024,128:0:1024,...
"""
import copy,dataclasses,gc,json,logging,os,sys,time
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s %(message)s')
from pathlib import Path
R=Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
import jax,jax.numpy as jnp,numpy as np
from qwen3vl.grpo import data,runtime
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib,params as params_lib,sampler as sampler_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.utils import load_processor
from tunix.rl.rollout import base_rollout

variants=[tuple(int(v) for v in x.split(':')) for x in sys.argv[1].split(',')]
batches=[b for b,_,_ in variants]
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false',
  '--set','runtime.run_id=qwen3vl-8b-geo3k-decode-batch-bench'])
runtime.initialize_jax(rollout_engine='vanilla')
rank=jax.process_index()
log=lambda **kw:print('BENCH '+json.dumps(dict(rank=rank,at=round(time.time(),3),**kw)),flush=True)
assert model_lib.KV_WRITE_MODE=='shared_cond',model_lib.KV_WRITE_MODE

stages=[]
_orig_stage=sampler_lib._log_rollout_stage
def _stage(stage,start=None,**fields):
    stages.append((stage,None if start is None else time.perf_counter()-start,fields))
    return _orig_stage(stage,start,**fields)
sampler_lib._log_rollout_stage=_stage

processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
mcfg=getattr(model_lib.ModelConfig,'qwen3vl_8b')();mcfg.decoder_attention_backend=CONFIG.decoder_attention_backend
rcfg=dataclasses.replace(mcfg,remat_config=model_lib.RematConfig.NONE)
rollout_config=base_rollout.RolloutConfig(max_tokens_to_generate=1024,max_prompt_length=CONFIG.rollout_prompt_len,
  temperature=CONFIG.temperature,top_p=CONFIG.top_p,top_k=CONFIG.top_k,eos_tokens=[-1],return_logprobs=True)
G=CONFIG.num_generations
order=json.loads(Path('/home/rebecca/geo3k-8b-v5p64-20261009/train-order-240.json').read_text());ds=data._load_hf_dataset(CONFIG.dataset_id,'train')
NP=2*max(batches)//G
prompts=[];images=[]
for local in range(NP):
    row=data.PrepareGeo3K().map(dict(ds[order[rank*NP+local]]))
    p=data.apply_chat_template(processor,row['question'],CONFIG.system_prompt)
    prompts+=[p]*G;images+=[row['image']]*G

def chip_memory():
    s=[d.memory_stats() or {} for d in jax.local_devices()]
    return dict(in_use_gib=round(max(x.get('bytes_in_use',0) for x in s)/2**30,2),peak_gib=round(max(x.get('peak_bytes_in_use',0) for x in s)/2**30,2))

t=time.time();mesh=runtime.make_local_rollout_mesh(True)
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,rcfg,mesh=mesh,dtype=jnp.bfloat16)
log(event='loaded',mesh=str(mesh.devices.shape),load_sec=round(time.time()-t,1),memory=chip_memory())
base=CONFIG.rollout_batch_size
def make_rollout(B,window):
    scale=max(1,B//base)
    sampler_lib.DECODE_WINDOW=window;jax.clear_caches()
    return qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(model=model,processor=processor,cache_config_or_size=CONFIG.rollout_cache_size,
        forced_vision_length=CONFIG.forced_vision_length*scale,forced_vision_windows=(CONFIG.forced_vision_windows-1)*scale+1,
        forced_vision_hw=CONFIG.forced_vision_hw*scale)
for bi,(B,window,new_tokens) in enumerate(variants):
    try:
        rollout=make_rollout(B,window)
        times=[];stages.clear()
        cfg=copy.copy(rollout_config);cfg.seed=1;cfg.max_tokens_to_generate=new_tokens
        out=runtime.generate_in_chunks(rollout,prompts[:2*B],images[:2*B],cfg,2,-9000-100*bi,host_config=CONFIG,
            progress_callback=lambda i,n,sec:times.append(sec))
        lens=[len(x) for x in out.tokens]
        dec=[s for n,s,_ in stages if n=='decode_done' and s is not None];pre=[s for n,s,_ in stages if n=='prefill_done' and s is not None]
        decode_sec=[round(d-p,3) for d,p in zip(dec,pre)]
        steps=max(lens[B:2*B])-1
        log(event='measured',batch=B,window=window,new_tokens=new_tokens,chunk_sec=[round(x,2) for x in times],decode_sec=decode_sec,
            prefill_sec=[round(p,2) for p in pre],min_len=min(lens),max_len=max(lens),decode_ms_per_step_warm=round(1000*decode_sec[1]/steps,3),
            row_tokens_per_sec_warm=round(B*steps/decode_sec[1],1),memory=chip_memory())
        del rollout;gc.collect()
    except Exception as exc:
        log(event='failed',batch=B,window=window,error=f'{type(exc).__name__}: {exc}'[:1500],memory=chip_memory())
# Greedy equivalence: window 0 vs 1024, 16 distinct prompts, 2048 new tokens (crosses the 2048/3072 phase bounds).
OUT=R/'analysis/decode-batch';greedy={}
for window in (0,1024):
    try:
        rollout=make_rollout(16,window)
        g=copy.copy(rollout_config);g.temperature=0.0;g.top_p=1.0;g.top_k=None;g.seed=0;g.max_tokens_to_generate=2048
        g.eos_tokens=runtime.qwen_stop_token_ids(processor)
        gout=runtime.generate_in_chunks(rollout,prompts[::G][:16],images[::G][:16],g,1,-9990-window,host_config=CONFIG)
        greedy[window]=dict(tokens=[[int(t) for t in x] for x in gout.tokens],logprobs=[[float(v) for v in x] for x in gout.logprobs])
        (OUT/f'greedy-window{window}-rank{rank}.json').write_text(json.dumps(greedy[window]))
        del rollout;gc.collect()
    except Exception as exc:
        log(event='greedy-failed',window=window,error=f'{type(exc).__name__}: {exc}'[:1500])
if len(greedy)==2:
    a,b=greedy[0],greedy[1024]
    same=sum(x==y for x,y in zip(a['tokens'],b['tokens']))
    common=[np.abs(np.asarray(x[:min(len(x),len(y))])-np.asarray(y[:min(len(x),len(y))])) for x,y in zip(a['logprobs'],b['logprobs'])]
    first_div=[next((i for i,(p,q) in enumerate(zip(x,y)) if p!=q),None) for x,y in zip(a['tokens'],b['tokens'])]
    log(event='greedy-compare',identical_rows=same,rows=len(a['tokens']),lens=[len(x) for x in a['tokens']],first_divergence=first_div,
        max_abs_dlogp=float(max(c.max() for c in common)),mean_abs_dlogp=float(np.mean(np.concatenate(common))))
log(event='done')
