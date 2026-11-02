"""[correctness] GRPO gradients and logps of the bf16 trainer vs a true fp32 reference, on-policy.

2 real Geo3K rows per host (own ragged images), natural-language completions (1500/1100 tokens), bucket 3072.
Reference: fp32 master params used directly (no bf16 compute view), vision modules computing in fp32, highest matmul
precision; mb1 per row. Behaviour logps = the reference logps (ratio ~1, as on-policy GRPO), advantages +1/+0.5.
Variants (QWEN3VL_LOGITS_F32 off/on): mb1, mb2, mb1 at bucket 4096 -> |g - g_ref| / |g_ref| and logp error.
Also dumps the tokens where bf16 mb1 logps differ from the reference by > 1 nat.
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
  '--set','checkpoint.disabled=true','--set','runtime.run_id=qwen3vl-v3-correctness'])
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
    tgt=runtime_lib.resolve_process_actor_vision_targets([e],config=CONFIG,phase=f'mb2check_{len(idx)}_{idx[0]}_{bucket}',max_patches=CONFIG.forced_vision_length,max_windows=CONFIG.forced_vision_windows,max_hw=CONFIG.forced_vision_hw,spatial_merge_size=cfg.vision_config.spatial_merge_size)[0]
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
VIS=[m for _,m in nnx.iter_graph(model.visual) if isinstance(m,nnx.Module) and hasattr(m,'dtype')]
def set_vis(dt):
    for m in VIS:
        try:m.dtype=dt
        except Exception:pass
_compute_view=training.compute_view
class Ref:
    """fp32 reference mode for everything traced inside."""
    def __enter__(self):
        training.compute_view=lambda m:m;set_vis(jnp.float32);jax.clear_caches()
        self.p=jax.default_matmul_precision('highest');self.p.__enter__()
    def __exit__(self,*a):
        self.p.__exit__(*a);training.compute_view=_compute_view;set_vis(jnp.bfloat16);jax.clear_caches()
def set_logits(flag):model_lib.LOGITS_F32=flag;jax.clear_caches()
def logps(e,tgt,fp32=False):
    kw=runner._global_actor_model_inputs(mesh,e,tgt)
    if fp32:kw['pixel_values']=kw['pixel_values'].astype(jnp.float32)
    lp=local_rows(training.logps_step(model,**kw))
    m=np.asarray(e.completion_mask).astype(bool)[:,1:]
    return [lp[r][m[r]] for r in range(lp.shape[0])],m
def grads(micros,fp32=False):
    acc=None
    scales=runtime_lib.global_completion_microbatch_loss_scales([e.completion_mask for e,_,_,_ in micros],'token-mean')
    for (e,old,tgt,adv),sc in zip(micros,scales):
        kw={**runner._global_actor_model_inputs(mesh,e,tgt),**runner._global_actor_loss_inputs(mesh,e,adv)}
        if fp32:kw['pixel_values']=kw['pixel_values'].astype(jnp.float32)
        kw['old_per_token_logps']=runtime_lib.make_process_global_array(mesh,old,batch_axis=0,dtype=np.float32)
        _,aux,acc=training.completion_grad_accumulate_step(model,acc,loss_scale=jnp.asarray(sc,jnp.float32),**kw,**STATIC)
    return acc
gnorm=lambda g:float(training.gradient_norm(g))
def rel(a,b):return gnorm(jax.tree.map(lambda x,y:x-y,a,b))/gnorm(b)
def full_old(e,lps):
    """Behaviour logps aligned like validate_and_align_behavior_logps output: completion positions filled."""
    m=np.asarray(e.completion_mask).astype(bool)[:,1:]
    out=np.zeros(m.shape,np.float32)
    for r in range(m.shape[0]):out[r][m[r]]=lps[r]
    return out
log(event='setup',grad_sharding=training.GRAD_SHARDING,image_sizes=[list(im.size) for im in images])
adv=lambda v:np.asarray(v,np.float32)
tok=processor.tokenizer
with mesh:
    E={k:enc(list(k[0]),k[1]) for k in [((0,),3072),((1,),3072),((0,1),3072),((0,),4096),((1,),4096)]}
    # Reference logps (on-policy behaviour logps for every variant).
    with Ref():
        ref={k:logps(E[k][0],E[k][2],fp32=True)[0] for k in [((0,),3072),((1,),3072)]}
    R0,R1=ref[((0,),3072)][0],ref[((1,),3072)][0]
    def old_for(idx,bucket):
        e=E[(idx,bucket)][0];return full_old(e,[R0 if i==0 else R1 for i in idx])
    # The aligned old logps must index the same tensor layout the step consumes: rebuild via the data helper.
    def micro(idx,bucket,a):
        e,_,t=E[(idx,bucket)]
        old=data_lib.validate_and_align_behavior_logps([comps[i] for i in idx],[R0 if i==0 else R1 for i in idx],e.completion_mask)
        return (e,old,t,adv(a))
    with Ref():
        g_ref=grads([micro((0,),3072,[1.0]),micro((1,),3072,[0.5])],fp32=True)
    nref=gnorm(g_ref);log(event='ref',grad_norm=nref)
    for flag in (False,True):
        set_logits(flag)
        l1=[logps(E[((i,),3072)][0],E[((i,),3072)][2])[0][0] for i in (0,1)]
        l2=logps(E[((0,1),3072)][0],E[((0,1),3072)][2])[0]
        l4=logps(E[((0,),4096)][0],E[((0,),4096)][2])[0][0]
        d=lambda a,b:dict(mean=round(float(np.abs(a-b).mean()),5),max=round(float(np.abs(a-b).max()),4))
        g1=grads([micro((0,),3072,[1.0]),micro((1,),3072,[0.5])]);r1=rel(g1,g_ref);del g1
        g2=grads([micro((0,1),3072,[1.0,0.5])]);r2=rel(g2,g_ref);del g2
        g4=grads([micro((0,),4096,[1.0]),micro((1,),4096,[0.5])]);r4=rel(g4,g_ref);del g4
        log(event='variant',logits_f32=flag,grad_rel_vs_ref=dict(mb1=round(r1,5),mb2=round(r2,5),mb1_bucket4096=round(r4,5)),
            logp_vs_ref=dict(mb1_row0=d(l1[0],R0),mb1_row1=d(l1[1],R1),mb2_row0=d(l2[0],R0),mb2_row1=d(l2[1],R1),mb1_4096_row0=d(l4,R0)))
        if flag:
            bad=np.argsort(-np.abs(l1[0]-R0))[:6]
            ctoks=comps[0]
            log(event='outliers',rows=[dict(pos=int(p),token=int(ctoks[p]),text=tok.decode([int(ctoks[p])]),ref=round(float(R0[p]),3),bf16=round(float(l1[0][p]),3),
                prev=tok.decode([int(t) for t in ctoks[max(0,p-6):p]])) for p in bad])
log(event='done')
