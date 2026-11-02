"""[bucket cost] (derived from mb2-bench) Gradient micro-step time at mb2 vs training sequence bucket L
(production layout: xla attention, remat block, GRAD_SHARDING=param, LOGITS_F32 from env). Rows: prompt left-padded to 512 (512x512 images: 256 vision tokens + text)
384 (real Geo3K prompts <= 350 tokens) + random completions of L-384 tokens -> sequence length exactly L.
Padding tokens cost the same as real ones, so this is the cost model for bucket choice.

Original docstring: [mb2 estimate] completion micro-batch 1 vs 2 rows per host for the v3 GRPO gradient micro-step (xla decoder attention,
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
K=int(os.environ.get('BENCH_K','8'))
PROMPT=512
BUCKETS=[int(x) for x in os.environ.get('BENCH_BUCKETS','1024,1536,2048,2560,3072,3584,4096,4480,4608,5120').split(',')]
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
_eb=encode_batch(processor,prompts[:1],[[images[0]]],vcfg=cfg.vision_config,max_length=PROMPT,padding='max_length',truncation=False,pad_to_multiple_of=128,padding_side='left')
log(event='patches',n=int(np.asarray(_eb.pixel_values).shape[0]))
pb=encode_batch(processor,prompts,[[im] for im in images],vcfg=cfg.vision_config,max_length=PROMPT,padding='max_length',truncation=False,pad_to_multiple_of=128,padding_side='left')
prompt_tokens=np.asarray(pb.input_tokens,np.int32)
rng=np.random.default_rng(1000+rank)
def build(nrows,BUCKET):
    comps=[rng.integers(200,150000,BUCKET-PROMPT).astype(np.int32) for _ in range(nrows)]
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
assert pb.input_tokens.shape[1]==PROMPT,pb.input_tokens.shape
training.GRAD_SHARDING='param';set_backend('xla')
for B in BUCKETS:
    try:
        e,old=build(2,B);adv=np.asarray([1.0,-1.0],np.float32)
        with mesh:
            kw=global_inputs(e,old,None,adv)
            t=time.time();loss,aux,acc=step(None,kw,0.5);jax.block_until_ready(acc);c1=time.time()-t
            t=time.time();loss,aux,acc=step(acc,kw,0.5);jax.block_until_ready(acc);c2=time.time()-t
            for _ in range(2):loss,aux,acc=step(acc,kw,0.5)
            jax.block_until_ready(acc)
            t=time.time()
            for _ in range(K):loss,aux,acc=step(acc,kw,0.5)
            jax.block_until_ready(acc);pipe=(time.time()-t)/K
        log(event='bucket',bucket=B,compile_first_s=round(c1,1),compile_second_s=round(c2,1),pipelined_step_s=round(pipe,4),mem=mem())
        del acc,kw,e,old
    except Exception as exc:
        log(event='bucket-failed',bucket=B,error=f'{type(exc).__name__}: {exc}'[:800],mem=mem())
log(event='done')
