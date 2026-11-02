"""[remat bench] Gradient micro-step time and peak HBM per decoder remat mode (QWEN3VL_REMAT block|dots|none) at
completion micro-batch 1 and 2, 5120 bucket, xla attention, equal 512x512 images, f32 logits, gradients sharded like params.
Variants run in increasing expected memory; peak_bytes_in_use is cumulative, so a variant's peak is reported only when it
raises the running peak (otherwise "<= previous").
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
VARIANTS=os.environ.get('BENCH_VARIANTS','block:1,dots:1,block:2,none:1,dots:2,none:2').split(',')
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
    mode,nrows=var.split(':');nrows=int(nrows)
    try:
        set_backend('xla');training.GRAD_SHARDING='param';model_lib.LOGITS_F32=True;model_lib.REMAT_MODE=mode;jax.clear_caches()
        peak_before=mem()['peak_gib']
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
        pk=mem()['peak_gib']
        r=dict(remat=mode,peak_gib=(pk if pk>peak_before else f'<= {peak_before}'),grad_shardings=[[list(x.shape),str(x.sharding.spec),list(x.addressable_shards[0].data.shape)] for x in leaves],variant=var,target=None if target is None else list(target),compile_first_s=round(c1,1),compile_second_s=round(c2,1),loss=loss0,grad_norm_2steps=g_norm,
               sync_step_s=round(float(np.median(ts)),4),pipelined_step_s=round(pipe,4),pipelined_with_input_build_s=round(pipe_build,4),
               per_row_s=round(pipe/nrows,4),mem=mem())
        results[var]=r;log(event='variant',**r)
        del acc,kw
    except Exception as exc:
        log(event='variant-failed',variant=var,error=f'{type(exc).__name__}: {exc}'[:800],mem=mem())
log(event='done')
