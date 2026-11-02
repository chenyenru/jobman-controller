"""[mb2 estimate] completion micro-batch 1 vs 2 rows per host for the v3 GRPO gradient micro-step (xla decoder attention,
5120 bucket), full v5p-64 actor mesh. Derived from analysis/train-bench/bench_train.py. Both rows use 512x512 images
(1024 patches each), so no vision padding is needed and the existing owner packing accepts 2 rows (one window per
row). Real per-row padding (ragged Geo3K images) is the code change this estimate is meant to justify.
Also checks the mb2 gradient against two mb1 steps with the runtime token-mean loss scales.
Variants ':rs' set training.GRAD_SHARDING='param' (gradients constrained to parameter specs -> reduce-scatter).
GC probe at the end: times JAX's own gc hook (jax._src.lib._xla_gc_callback -> collect_garbage) and the effect of a
forced gc.collect() right after dispatch vs none, on pipelined mb1 steps (GC otherwise disabled after freeze).
"""

import json,os,sys,time,logging
import numpy as np
logging.basicConfig(level=logging.WARNING)
import jax,jax.numpy as jnp
from flax import nnx
from qwen3vl import model as model_lib
from qwen3vl.grpo import config as config_lib,data as data_lib,runtime as runtime_lib,training,runner
from qwen3vl.utils import resolve_model_dir
R='/home/rebecca/geo3k-8b-v3-v5p64-20261011'
K=int(os.environ.get('BENCH_K','12'))
VARIANTS=os.environ.get('BENCH_VARIANTS','xla:1,xla:1:rs,xla:2,xla:2:rs').split(',')
CONFIG=config_lib.load_config(['--config',f'{R}/config-train.yaml','--set','logging.wandb_enabled=false',
  '--set','checkpoint.disabled=true','--set','runtime.run_id=qwen3vl-v3-train-bench-'+os.environ.get('BENCH_TAG','a')])
runtime_lib.initialize_jax(rollout_engine='vanilla')
rank=jax.process_index()
def log(**kw):print('BENCH '+json.dumps(dict(rank=rank,at=round(time.time(),3),**kw)),flush=True)
def mem():
    s=[d.memory_stats() or {} for d in jax.local_devices()]
    return dict(in_use_gib=round(max(x.get('bytes_in_use',0) for x in s)/2**30,2),peak_gib=round(max(x.get('peak_bytes_in_use',0) for x in s)/2**30,2),limit_gib=round(max(x.get('bytes_limit',0) for x in s)/2**30,2))
cfg=getattr(model_lib.ModelConfig,f'qwen3vl_{CONFIG.model_size}')()
cfg.decoder_attention_backend='xla';cfg.remat_config=model_lib.RematConfig.BLOCK
mesh=runtime_lib.make_actor_mesh(CONFIG.mesh_shape)
t=time.time()
model,ref_model,processor=runtime_lib.load_model_stack(CONFIG,model_directory=resolve_model_dir(CONFIG.model_id),model_config=cfg,actor_mesh=mesh)
assert ref_model is None
log(event='loaded',sec=round(time.time()-t,1),mem=mem())
cfgs={id(n.config):n.config for _,n in nnx.iter_graph(model) if isinstance(getattr(n,'config',None),model_lib.ModelConfig)}
log(event='config-objects',n=len(cfgs))
def set_backend(b):
    for c in cfgs.values():c.decoder_attention_backend=b
# Data: 2 real prompts per host, 4096-token completions -> bucket 5120.
ds=data_lib._load_hf_dataset(CONFIG.dataset_id,'train')
from qwen3vl.utils import encode_batch
rows=[data_lib.PrepareGeo3K().map(dict(ds[100+rank*2+i])) for i in range(2)]
# 512x512 -> 32x32 patches of 16 px = 1024 patches = the padded actor target, so 2-row packing needs no padding.
for r in rows:r['image']=r['image'].convert('RGB').resize((512,512))
prompts=[data_lib.apply_chat_template(processor,r['question'],CONFIG.system_prompt) for r in rows]
images=[r['image'] for r in rows]
_eb=encode_batch(processor,prompts[:1],[[images[0]]],vcfg=cfg.vision_config,max_length=CONFIG.rollout_prompt_len,padding='max_length',truncation=False,pad_to_multiple_of=128,padding_side='left')
log(event='patches',n=int(np.asarray(_eb.pixel_values).shape[0]))
pb=encode_batch(processor,prompts,[[im] for im in images],vcfg=cfg.vision_config,max_length=CONFIG.rollout_prompt_len,padding='max_length',truncation=False,pad_to_multiple_of=128,padding_side='left')
prompt_tokens=np.asarray(pb.input_tokens,np.int32)
rng=np.random.default_rng(1000+rank)
comps=[rng.integers(200,150000,4096).astype(np.int32) for _ in range(2)]
BUCKET=5120
def build(nrows):
    e=data_lib.build_exact_trajectory(processor,prompts[:nrows],images[:nrows],prompt_tokens[:nrows],comps[:nrows],vcfg=cfg.vision_config,max_seq_len=BUCKET)
    old=data_lib.validate_and_align_behavior_logps(comps[:nrows],[np.zeros(len(c),np.float32) for c in comps[:nrows]],e.completion_mask)
    return e,old
def global_inputs(e,old,target,adv):
    kw={**runner._global_actor_model_inputs(mesh,e,target),**runner._global_actor_loss_inputs(mesh,e,adv)}
    kw['old_per_token_logps']=runtime_lib.make_process_global_array(mesh,old,batch_axis=0,dtype=np.float32)
    return kw
STATIC=dict(ref_per_token_logps=None,clip_eps_low=0.2,clip_eps_high=0.28,clip_ratio_c=3.0,kl_coeff=0.0,loss_agg_mode='token-mean',log_metrics=True)
def step(acc,kw,scale):
    return training.completion_grad_accumulate_step(model,acc,loss_scale=jnp.asarray(scale,jnp.float32),**kw,**STATIC)
def gnorm(g):return float(training.gradient_norm(g))
results={}
for var in VARIANTS:
    backend,nrows,*opt=var.split(':');nrows=int(nrows)
    try:
        set_backend(backend)
        training.GRAD_SHARDING='param' if opt==['rs'] else '';jax.clear_caches()
        e,old=build(nrows)
        target=None  # equal 1024-patch images: no vision padding, one window per row (owner packing accepts this)
        adv=np.asarray([1.0,-1.0][:nrows],np.float32)
        with mesh:
            kw=global_inputs(e,old,target,adv)
            t=time.time();loss,aux,acc=step(None,kw,0.5);jax.block_until_ready(acc);c1=time.time()-t
            t=time.time();loss,aux,acc=step(acc,kw,0.5);jax.block_until_ready(acc);c2=time.time()-t
            g_norm=gnorm(acc);loss0=float(loss)
            ts=[]
            for _ in range(4):
                t=time.time();loss,aux,acc=step(acc,kw,0.5);jax.block_until_ready(acc);ts.append(time.time()-t)
            t=time.time()
            for _ in range(K):loss,aux,acc=step(acc,kw,0.5)
            jax.block_until_ready(acc);pipe=(time.time()-t)/K
            t=time.time()
            for _ in range(K):
                kw2=global_inputs(e,old,target,adv);loss,aux,acc=step(acc,kw2,0.5)
            jax.block_until_ready(acc);pipe_build=(time.time()-t)/K
        leaves=[x for x in jax.tree.leaves(acc) if x.ndim==2][:3]
        r=dict(grad_shardings=[[list(x.shape),str(x.sharding.spec),list(x.addressable_shards[0].data.shape)] for x in leaves],variant=var,target=None if target is None else list(target),compile_first_s=round(c1,1),compile_second_s=round(c2,1),loss=loss0,grad_norm_2steps=g_norm,
               sync_step_s=round(float(np.median(ts)),4),pipelined_step_s=round(pipe,4),pipelined_with_input_build_s=round(pipe_build,4),
               per_row_s=round(pipe/nrows,4),mem=mem())
        results[var]=r;log(event='variant',**r)
        del acc,kw
    except Exception as exc:
        log(event='variant-failed',variant=var,error=f'{type(exc).__name__}: {exc}'[:800],mem=mem())
# GC mechanism probe (mb1, default grad sharding).
import gc
from jax._src import lib as _jlib
_hook_t=[]
_orig_hook=_jlib._xla_gc_callback
def _timed_hook(*a):
    t=time.perf_counter();_orig_hook(*a);_hook_t.append(time.perf_counter()-t)
gc.callbacks[:]=[_timed_hook if cb is _orig_hook else cb for cb in gc.callbacks]
try:
    set_backend('xla');training.GRAD_SHARDING='';jax.clear_caches()
    with mesh:
        e,old=build(1);kw=global_inputs(e,old,None,np.asarray([1.0],np.float32))
        _,_,acc=step(None,kw,0.5);_,_,acc=step(acc,kw,0.5);jax.block_until_ready(acc)
        gc.collect();gc.freeze();gc.disable()
        for mode in ('none','collect-after-dispatch','collect-before-dispatch','hook-only-after-dispatch'):
            ts=[];hook=[]
            for k in range(8):
                _hook_t.clear();t=time.time()
                if mode=='collect-before-dispatch':gc.collect()
                loss,aux,acc=step(acc,kw,0.5)
                if mode=='collect-after-dispatch':gc.collect()
                if mode=='hook-only-after-dispatch':_timed_hook('start',{})
                float(np.asarray(loss));ts.append(round(time.time()-t,4));hook.append([round(x,4) for x in _hook_t])
            log(event='gc-probe',mode=mode,step_s=ts,hook_s=hook)
        gc.enable()
except Exception as exc:
    log(event='gc-probe-failed',error=f'{type(exc).__name__}: {exc}'[:800])
# Correctness: micro-batch 2 vs two micro-batch-1 steps with the runtime's token-mean loss scales (xla).
for _gs in ('','param'):
  training.GRAD_SHARDING=_gs;jax.clear_caches()
  try:
    set_backend('xla')
    with mesh:
        e2,old2=build(2);e1a=data_lib.build_exact_trajectory(processor,prompts[:1],images[:1],prompt_tokens[:1],comps[:1],vcfg=cfg.vision_config,max_seq_len=BUCKET)
        e1b=data_lib.build_exact_trajectory(processor,prompts[1:2],images[1:2],prompt_tokens[1:2],comps[1:2],vcfg=cfg.vision_config,max_seq_len=BUCKET)
        o1a=data_lib.validate_and_align_behavior_logps(comps[:1],[np.zeros(4096,np.float32)],e1a.completion_mask)
        o1b=data_lib.validate_and_align_behavior_logps(comps[1:2],[np.zeros(4096,np.float32)],e1b.completion_mask)
        sa,sb=runtime_lib.global_completion_microbatch_loss_scales([e1a.completion_mask,e1b.completion_mask],'token-mean')
        (s2,)=runtime_lib.global_completion_microbatch_loss_scales([e2.completion_mask],'token-mean')
        _,_,g2=step(None,global_inputs(e2,old2,None,np.asarray([1.0,-1.0],np.float32)),s2)
        _,_,g1=step(None,global_inputs(e1a,o1a,None,np.asarray([1.0],np.float32)),sa)
        _,_,g1=step(g1,global_inputs(e1b,o1b,None,np.asarray([-1.0],np.float32)),sb)
        diff=jax.tree.map(lambda a,b:a-b,g2,g1)
        # Per-leaf fingerprints (norm, sum) of the first 6 leaves, comparable across grad-sharding modes.
        fp=[[round(float(jnp.linalg.norm(x.astype(jnp.float32))),9),round(float(jnp.sum(x.astype(jnp.float32))),9)] for x in jax.tree.leaves(g1)[:6]]
        log(event='mb2-equivalence',grad_sharding=_gs,scales=[float(sa),float(sb),float(s2)],norm_mb2=gnorm(g2),norm_2xmb1=gnorm(g1),norm_diff=gnorm(diff),leaf_fingerprints_2xmb1=fp)
        del g1,g2,diff
  except Exception as exc:
    log(event='equivalence-failed',grad_sharding=_gs,error=f'{type(exc).__name__}: {exc}'[:800])
log(event='done')
