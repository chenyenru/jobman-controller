"""[stall repro] Benchmark the v3 GRPO gradient micro-step on the full v5p-64 actor mesh (all 8 hosts), per variant:
decoder attention (xla | splash-position-gqa-v1) x completion micro-batch rows per host (1 | 2), at the 5120 bucket.

Uses the runner's own setup (load_model_stack, actor mesh), encoder (data.build_exact_trajectory), vision target
resolution, global input builders and the jitted training.completion_grad_accumulate_step. Real Geo3K train
prompts/images; completions are 4096 random text tokens (timing/memory only); behaviour logps = 0.
No optimizer update, no checkpoints, no W&B, nothing written outside this directory and logs/.

Per variant: compile (accumulator None, then State), sync-per-step device time, pipelined throughput over K
micro-steps with inputs pre-built (device bound) and with per-micro input building (as in the runner), peak HBM.
Correctness: loss/grad-norm xla vs splash; micro-batch 2 vs two micro-batch-1 steps with runtime loss scales.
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
VARIANTS=os.environ.get('BENCH_VARIANTS','splash-position-gqa-v1:1,splash-position-gqa-v1:2,xla:1,xla:2').split(',')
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

# ---- Stall reproduction: optimizer state resident, real bucket mix in longest-first order, fresh inputs every micro,
# one host sync per micro (as with QWEN3VL_DEBUG_NONFINITE=1), full TPU memory stats per micro.
set_backend('xla')
optimizer,_=training.create_optimizer(model,mesh,CONFIG)
log(event='optimizer',mem=mem())
def fullmem():
    s=jax.local_devices()[0].memory_stats() or {}
    return {k:(round(v/2**30,3) if isinstance(v,int) and v>2**20 else v) for k,v in s.items()}
log(event='memory-keys',stats=fullmem())
ORDER=[5120]*50+[4096]*8+[3072]*13+[2048]*25
built={}
def micro_inputs(bucket):
    L=bucket-CONFIG.rollout_prompt_len
    comp=[comps[0][:L]]
    e=data_lib.build_exact_trajectory(processor,prompts[:1],images[:1],prompt_tokens[:1],comp,vcfg=cfg.vision_config,max_seq_len=bucket)
    old=data_lib.validate_and_align_behavior_logps(comp,[np.zeros(L,np.float32)],e.completion_mask)
    if bucket not in built:
        built[bucket]=runtime_lib.resolve_process_actor_vision_targets([e],config=CONFIG,phase=f'stall_vision_{bucket}',max_patches=CONFIG.forced_vision_length,max_windows=CONFIG.forced_vision_windows,max_hw=CONFIG.forced_vision_hw,spatial_merge_size=cfg.vision_config.spatial_merge_size)[0]
    return global_inputs(e,old,built[bucket],np.asarray([1.0],np.float32))
with mesh:
    for b in sorted(set(ORDER),reverse=True):  # compile every bucket (acc None + acc State) before timing
        t=time.time();kw=micro_inputs(b);_,_,acc=step(None,kw,0.01);_,_,acc=step(acc,kw,0.01);jax.block_until_ready(acc);del acc
        log(event='compiled',bucket=b,sec=round(time.time()-t,1),mem=mem())
    import gc
    _gc_start={}
    def _gc_cb(phase,info):
        if phase=='start':_gc_start['t']=time.time()
        else:
            dt=time.time()-_gc_start.get('t',time.time())
            if info['generation']==2 or dt>0.05:
                print('GC '+json.dumps(dict(rank=rank,t=round(_gc_start['t'],3),gen=info['generation'],sec=round(dt,4),collected=info['collected'],frozen=gc.get_freeze_count())),flush=True)
    gc.callbacks.append(_gc_cb)
    log(event='gc-state',thresholds=gc.get_threshold(),counts=gc.get_count(),tracked=len(gc.get_objects()))
    for rep in range(2):
        if rep==1:
            gc.collect();gc.freeze();log(event='gc-frozen',frozen=gc.get_freeze_count())
        acc=None;times=[]
        for k,b in enumerate(ORDER):
            t=time.time();kw=micro_inputs(b);loss,aux,acc=step(acc,kw,0.01);float(np.asarray(loss));dt=time.time()-t
            fm=fullmem();times.append(dt)
            print('STALL '+json.dumps(dict(rank=rank,rep=rep,k=k,bucket=b,t0=round(t,3),sec=round(dt,4),mem=fm)),flush=True)
        t=time.time();gn=training.apply_completion_grads(model,optimizer,acc);float(gn);apply_s=time.time()-t
        slow=[(k,round(x,2)) for k,x in enumerate(times) if x>1.2]
        log(event='stall-rep',rep=rep,total_s=round(sum(times),1),n_slow=len(slow),slow=slow[:40],apply_s=round(apply_s,2),mem=mem())
        del acc
log(event='done')
