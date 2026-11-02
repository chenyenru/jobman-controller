"""[mb2 vs a true fp32 reference] fp32 params + fp32 vision compute + highest matmul precision. Layer-by-layer: where does the bf16 batch-2 program lose precision? Previously: [mb2 vs fp32 reference] Which of micro-batch 1 / 2 (bf16 compute) is closer to an fp32 forward, and does completion micro-batch 2 (per-row vision padding, dev-opt3) numerically equivalent to micro-batch 1?

Real Geo3K train prompts with their original (ragged) images, 2 rows per host; completions are natural-language token
streams (each row's own question text, repeated) of 1500 and 1100 tokens, bucket 3072. Compares, per host row:
* per-token completion logps: mb2 row vs the same row alone (mb1), and the noise floor mb1 at bucket 3072 vs 4096;
* gradients (advantages +1.0/+0.5, runtime token-mean scales): mb2 vs two mb1 steps, and the floor: the same two mb1
  steps at bucket 4096 vs 3072. Reports |diff|/|ref| for the whole tree. GRAD_SHARDING as set in the environment.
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
CONFIG=config_lib.load_config(['--config',f'{R}/config-train.yaml','--set','logging.wandb_enabled=false',
  '--set','checkpoint.disabled=true','--set','runtime.run_id=qwen3vl-v3-mb2-check'])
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
ds=data_lib._load_hf_dataset(CONFIG.dataset_id,'train')
rows=[data_lib.PrepareGeo3K().map(dict(ds[100+rank*2+i])) for i in range(2)]
prompts=[data_lib.apply_chat_template(processor,r['question'],CONFIG.system_prompt) for r in rows]
images=[r['image'] for r in rows]
from qwen3vl.utils import encode_batch
pb=encode_batch(processor,prompts,[[im] for im in images],vcfg=cfg.vision_config,max_length=CONFIG.rollout_prompt_len,padding='max_length',truncation=False,pad_to_multiple_of=128,padding_side='left')
prompt_tokens=np.asarray(pb.input_tokens,np.int32)
def natural(i,n):
    ids=processor.tokenizer(rows[i]['question']+' Let us think step by step. ',add_special_tokens=False)['input_ids']
    return np.asarray((ids*(n//len(ids)+1))[:n],np.int32)
comps=[natural(0,1500),natural(1,1100)]
def enc(idx,bucket):
    e=data_lib.build_exact_trajectory(processor,[prompts[i] for i in idx],[images[i] for i in idx],prompt_tokens[idx],[comps[i] for i in idx],vcfg=cfg.vision_config,max_seq_len=bucket)
    old=data_lib.validate_and_align_behavior_logps([comps[i] for i in idx],[np.full(len(comps[i]),-1.0,np.float32) for i in idx],e.completion_mask)
    tgt=runtime_lib.resolve_process_actor_vision_targets([e],config=CONFIG,phase=f'mb2diag_{"_".join(map(str,idx))}_{bucket}',max_patches=CONFIG.forced_vision_length,max_windows=CONFIG.forced_vision_windows,max_hw=CONFIG.forced_vision_hw,spatial_merge_size=cfg.vision_config.spatial_merge_size)[0]
    return e,old,tgt
def local_rows(x):
    by={}
    for s in x.addressable_shards:by.setdefault(s.index[0].start or 0,np.asarray(s.data))
    return np.concatenate([by[k] for k in sorted(by)],axis=0)
def comp_logps(e,tgt):
    lp=local_rows(training.logps_step(model,**runner._global_actor_model_inputs(mesh,e,tgt)))
    m=np.asarray(e.completion_mask).astype(bool)[:,1:]
    return [lp[r][m[r]] for r in range(lp.shape[0])]
STATIC=dict(ref_per_token_logps=None,clip_eps_low=0.2,clip_eps_high=0.28,clip_ratio_c=3.0,kl_coeff=0.0,loss_agg_mode='token-mean',log_metrics=True)
def grads(micros):
    acc=None
    masks=[e.completion_mask for e,_,_,_ in micros]
    scales=runtime_lib.global_completion_microbatch_loss_scales(masks,'token-mean')
    for (e,old,tgt,adv),sc in zip(micros,scales):
        kw={**runner._global_actor_model_inputs(mesh,e,tgt),**runner._global_actor_loss_inputs(mesh,e,adv)}
        kw['old_per_token_logps']=runtime_lib.make_process_global_array(mesh,old,batch_axis=0,dtype=np.float32)
        _,_,acc=training.completion_grad_accumulate_step(model,acc,loss_scale=jnp.asarray(sc,jnp.float32),**kw,**STATIC)
    return acc,[float(x) for x in scales]
gnorm=lambda g:float(training.gradient_norm(g))
def rel(a,b):return gnorm(jax.tree.map(lambda x,y:x-y,a,b))/gnorm(b)
def stats(a,b):d=np.abs(a-b);return dict(max=float(d.max()),mean=float(d.mean()),n=int(d.size))
from qwen3vl import vision as vision_lib
CAP=[]
def hook(cls,name,pick=lambda out:out):
    orig=cls.__call__
    def wrapped(self,*a,**k):
        out=orig(self,*a,**k);CAP.append((name,pick(out)));return out
    cls.__call__=wrapped
hook(vision_lib.VisionAttention,'vattn');hook(vision_lib.VisionBlock,'vblock');hook(vision_lib.VisionPatchMerger,'vmerge')
hook(model_lib.DecoderLayer,'dlayer',lambda out:out[1])
REP=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec('fsdp'))
VIS_MODULES=[m for _,m in nnx.iter_graph(model.visual) if isinstance(m,nnx.Module) and hasattr(m,'dtype')]
def set_vision_dtype(dt):
    for m in VIS_MODULES:
        try:m.dtype=dt
        except Exception:pass
def captured(e,tgt,fp32):
    kw=runner._global_actor_model_inputs(mesh,e,tgt)
    names=[]
    @nnx.jit
    def f(m,input_tokens,positions,pixel_values,vision_grid,padding_mask):
        CAP.clear()
        mm=m if fp32 else training.compute_view(m)
        with jax.default_matmul_precision('highest' if fp32 else 'default'):
          logits,_=mm(input_tokens,positions,pixel_values.astype(jnp.float32) if fp32 else pixel_values,vision_grid,cache=None,padding_mask=padding_mask)
          lp=training.selected_token_logps(logits[:,:-1,:].astype(jnp.float32),input_tokens[:,1:])
        names[:]=[n for n,_ in CAP]
        return lp,[jax.lax.with_sharding_constraint(x.astype(jnp.float32),REP) for _,x in CAP]
    if fp32:set_vision_dtype(jnp.float32)
    try:lp,outs=f(model,**kw)
    finally:set_vision_dtype(jnp.bfloat16)
    return names,local_rows(lp),[local_rows(x) for x in outs]
def rel(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64);return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
with mesh:
    e01,_,t01=enc([0,1],3072);ea,_,ta=enc([0],3072);eb,_,tb=enc([1],3072)
    names,l2,m2=captured(e01,t01,False)
    _,l2f,_=captured(e01,t01,True)
    res={};lps={}
    m_comp=np.asarray(e01.completion_mask).astype(bool)[:,1:]
    for r,(e1,t1) in enumerate(((ea,ta),(eb,tb))):
        _,l1,b16=captured(e1,t1,False);_,l1f,f32=captured(e1,t1,True)
        mc=np.asarray(e1.completion_mask).astype(bool)[0,1:]
        A=lambda x:x[0][mc];B=lambda x:x[r][m_comp[r]]
        dd=lambda a,b:dict(mean=round(float(np.abs(a-b).mean()),5),max=round(float(np.abs(a-b).max()),4))
        lps[r]=dict(mb1bf16_vs_ref=dd(A(l1),A(l1f)),mb2bf16_vs_ref=dd(B(l2),A(l1f)),ref_mb2_vs_ref_mb1=dd(B(l2f),A(l1f)))
        counts=int(np.asarray(e1.vision_grid.row_token_counts)[0]);valid=np.asarray(e1.input_mask)[0].astype(bool)
        rows=[]
        for k,name in enumerate(names):
            x2=m2[k][r];x1=b16[k][0];xf=f32[k][0]
            if name in ('vattn','vblock'):sl=(slice(0,counts*4),)
            elif name=='vmerge':sl=(slice(0,counts),)
            else:sl=(valid,)
            x2,x1,xf=x2[sl],x1[sl],xf[sl]
            rows.append([name,round(rel(x1,xf),5),round(rel(x2,xf),5),round(rel(x2,x1),5)])
        res[r]=rows
    log(event='logps-vs-true-fp32',rows=lps)
    for r in res:
        log(event='bisect',row=r,cols=['name','mb1bf16_vs_fp32','mb2bf16_vs_fp32','mb2_vs_mb1'],rows=res[r])
log(event='done')
