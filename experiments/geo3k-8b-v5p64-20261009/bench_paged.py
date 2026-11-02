"""A/B benchmark: dense vs length-aware paged decode attention for the 8B Geo3K rollout.

Runs on all eight hosts (generate_in_chunks exchanges vision shapes across hosts) with the production
rollout settings: fsdp4 layout, cache 5120, prompt 1024, rollout batch 64, temperature 1.0, up to 4,096 new
tokens, real Geo3K training prompts (5 generations each). The model is loaded once; each variant toggles the
paged_decode module globals and builds a fresh rollout (fresh jit). Writes nothing to GCS.

Per variant: one warm-up chunk (compile) + one measured chunk at batch 64 with the same seed, and a greedy
512-token pass over 16 distinct prompts whose tokens/logprobs are saved for comparison against dense.

usage: bench_paged.py <variants, e.g. dense,paged8,paged8-kv,paged8-batch,paged4-kv>
"""
import copy,dataclasses,gc,json,logging,os,sys,time
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s %(message)s')
from pathlib import Path
R=Path('/home/rebecca/geo3k-8b-v5p64-20261009');OUT=R/'profile'/'paged-bench'
import jax,jax.numpy as jnp,numpy as np
from qwen3vl.grpo import data,runtime
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib,params as params_lib,paged_decode,sampler as sampler_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.utils import load_processor
from tunix.rl.rollout import base_rollout

VARIANTS={'dense':None,
  'paged8':dict(PAGES_PER_COMPUTE_BLOCK=8,MEGACORE=''),
  'paged8-kv':dict(PAGES_PER_COMPUTE_BLOCK=8,MEGACORE='kv_head'),
  'paged8-batch':dict(PAGES_PER_COMPUTE_BLOCK=8,MEGACORE='batch'),
  'paged4-kv':dict(PAGES_PER_COMPUTE_BLOCK=4,MEGACORE='kv_head'),
  'paged16-kv':dict(PAGES_PER_COMPUTE_BLOCK=16,MEGACORE='kv_head')}
variants=sys.argv[1].split(',')
assert all(v in VARIANTS for v in variants),variants
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false',
  '--set','runtime.run_id=qwen3vl-8b-geo3k-paged-bench'])
runtime.initialize_jax(rollout_engine='vanilla')
rank=jax.process_index();OUT.mkdir(parents=True,exist_ok=True)
log=lambda **kw:print('BENCH '+json.dumps(dict(rank=rank,at=time.time(),**kw)),flush=True)

# Record the sampler's own stage timings (seconds since generate start) so decode time excludes host work.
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
rollout_config=base_rollout.RolloutConfig(max_tokens_to_generate=CONFIG.max_new_tokens,max_prompt_length=CONFIG.rollout_prompt_len,
  temperature=CONFIG.temperature,top_p=CONFIG.top_p,top_k=CONFIG.top_k,eos_tokens=runtime.qwen_stop_token_ids(processor),return_logprobs=True)
B=CONFIG.rollout_batch_size

order=json.loads((R/'train-order-240.json').read_text());ds=data._load_hf_dataset(CONFIG.dataset_id,'train')
prompts=[];images=[]
for local in range(64):
    row=data.PrepareGeo3K().map(dict(ds[order[(local//16)*128+rank*16+local%16]]))
    p=data.apply_chat_template(processor,row['question'],CONFIG.system_prompt)
    prompts+=[p]*5;images+=[row['image']]*5

def chip_memory():
    out=[]
    for d in jax.local_devices():
        s=d.memory_stats() or {}
        out.append(dict(in_use_gib=round(s.get('bytes_in_use',0)/2**30,2),peak_gib=round(s.get('peak_bytes_in_use',0)/2**30,2)))
    return out

def stage_times():
    d={}
    for name,sec,_ in stages:
        if sec is not None:d.setdefault(name,[]).append(round(sec,2))
    return d

t=time.time();mesh=runtime.make_local_rollout_mesh(True)
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,rcfg,mesh=mesh,dtype=jnp.bfloat16)
log(event='loaded',mesh=str(mesh.devices.shape),axes=list(mesh.axis_names),load_sec=round(time.time()-t,1),memory=chip_memory())
paged_defaults=dict(PAGES_PER_COMPUTE_BLOCK=paged_decode.PAGES_PER_COMPUTE_BLOCK,MEGACORE=paged_decode.MEGACORE)
for vi,variant in enumerate(variants):
    knobs=VARIANTS[variant]
    # Coordination-service keys include the step argument: unique per variant (and per launch via BENCH_KEY_BASE).
    key=-int(os.environ.get('BENCH_KEY_BASE','7000'))-100*vi
    paged_decode.ENABLED=knobs is not None
    for k,v in {**paged_defaults,**(knobs or {})}.items():setattr(paged_decode,k,v)
    jax.clear_caches()
    rollout=qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(model=model,processor=processor,cache_config_or_size=CONFIG.rollout_cache_size,
        forced_vision_length=CONFIG.forced_vision_length,forced_vision_windows=CONFIG.forced_vision_windows,forced_vision_hw=CONFIG.forced_vision_hw)
    try:
        times=[];stages.clear()
        cfg=copy.copy(rollout_config);cfg.seed=1
        out=runtime.generate_in_chunks(rollout,prompts[:2*B],images[:2*B],cfg,2,key-1,host_config=CONFIG,
            progress_callback=lambda i,n,sec:times.append(sec))
        lens=[len(x) for x in out.tokens];per_chunk=[max(lens[i*B:(i+1)*B]) for i in range(2)]
        st=stage_times()
        dec=st.get('decode_done',[None,None]);pre=st.get('prefill_done',[None,None])
        # decode_done/prefill_done are seconds since generate start; decode-only = difference.
        decode_sec=[round(d-p,2) if d is not None and p is not None else None for d,p in zip(dec,pre)]
        log(event='measured',variant=variant,batch=B,chunk_sec=[round(x,2) for x in times],decode_sec=decode_sec,
            max_generated=per_chunk,mean_generated=round(float(np.mean(lens)),1),
            decode_ms_per_step_warm=round(1000*decode_sec[1]/max(per_chunk[1],1),2) if decode_sec[1] else None,
            tokens_per_sec_warm=round(sum(lens[B:2*B])/times[1],1),stages=st,memory=chip_memory())
        g=copy.copy(rollout_config);g.temperature=0.0;g.top_p=1.0;g.top_k=None;g.seed=0;g.max_tokens_to_generate=512
        gout=runtime.generate_in_chunks(rollout,prompts[::5][:16],images[::5][:16],g,1,key-2,host_config=CONFIG)
        lp=getattr(gout,'logprobs',None)
        (OUT/f'greedy-{variant}-rank{rank}.json').write_text(json.dumps(dict(variant=variant,rank=rank,
            tokens=[[int(t) for t in x] for x in gout.tokens],
            logprobs=None if lp is None else [[float(v) for v in x] for x in lp],texts=list(gout.text))))
        log(event='greedy-saved',variant=variant,n=len(gout.text))
    except Exception as exc:
        log(event='failed',variant=variant,error=f'{type(exc).__name__}: {exc}'[:1500],memory=chip_memory())
        if variant=='dense':raise
    del rollout;gc.collect()
log(event='done')
