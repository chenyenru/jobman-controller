"""[correctness v2] bf16 trainer vs a dtype-audited fp32 reference on REAL sampled completions (review 2 fixes).

Per host: one Geo3K train prompt (own image) x 8 generations sampled by the production rollout (bf16, local fsdp4,
T=1, 4096 tokens, real stop tokens); row a = longest, row b = shortest completion. Buckets are resolved across hosts.
Reference (Ref): fp32 master params used directly, every ModelConfig.param_dtype=f32 (vision/deepstack embeddings are
cast to it), vision modules in f32, dense f32 segment attention instead of the Splash kernel, f32 pixels, highest
matmul precision; mb1 at each row's bucket. Dtypes of vision/decoder outputs are audited during the Ref trace.
bf16 variants (QWEN3VL_LOGITS_F32=1 unless noted): mb1 (natural buckets), mb1 with row b at the next bucket,
mb2 (both rows, max bucket), mb1 without f32 logits (logps only). Advantages a=+1.0, b=-0.7 (mixed sign).
A. logps vs Ref per row, direct mb2-vs-mb1 and bucket-vs-bucket, sampler (behaviour) logps vs Ref and vs mb1 (C4).
B. ratio-1 gradients (old = each config's own logps): rel error, measured cosine and norm vs Ref; direct mb2-vs-mb1
   and bucket-vs-bucket; clip statistics.
C. realistic gradients (old = sampler logps, as in training): same metrics + clip fractions.
Rows are dumped (prompt, image, completion ids) for an independent HF fp32 check.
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
  '--set','checkpoint.disabled=true','--set','runtime.run_id=qwen3vl-v3-correctness2'])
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
import copy,dataclasses,gc
def local_rows(x):
    by={}
    for sh in x.addressable_shards:by.setdefault(sh.index[0].start or 0,np.asarray(sh.data))
    return np.concatenate([by[k] for k in sorted(by)],axis=0)
STATIC=dict(ref_per_token_logps=None,clip_eps_low=0.2,clip_eps_high=0.28,clip_ratio_c=3.0,kl_coeff=0.0,loss_agg_mode='token-mean',log_metrics=True)
gnorm=lambda g:float(training.gradient_norm(g))
def rel(a,b):return gnorm(jax.tree.map(lambda x,y:x-y,a,b))/gnorm(b)
from qwen3vl import vision as vision_lib, params as params_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from tunix.rl.rollout import base_rollout
OUT=R+'/analysis/correctness2'
os.makedirs(OUT,exist_ok=True)
assert model_lib.LOGITS_F32, 'run with QWEN3VL_LOGITS_F32=1'
BUCKETS=(2048,3072,4096,5120)
ds=data_lib._load_hf_dataset(CONFIG.dataset_id,'train')
row=data_lib.PrepareGeo3K().map(dict(ds[200+rank]))
prompt=data_lib.apply_chat_template(processor,row['question'],CONFIG.system_prompt);image=row['image']
G=8
# ---- rollout with the production sampler
rmesh=runtime_lib.make_local_rollout_mesh(True)
rcfg=dataclasses.replace(cfg,remat_config=model_lib.RematConfig.NONE)
rmodel=params_lib.create_model_from_safe_tensors(CONFIG.model_id,rcfg,mesh=rmesh,dtype=jnp.bfloat16)
rollout=qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(model=rmodel,processor=processor,cache_config_or_size=CONFIG.rollout_cache_size,
    forced_vision_length=CONFIG.forced_vision_length,forced_vision_windows=CONFIG.forced_vision_windows,forced_vision_hw=CONFIG.forced_vision_hw)
rc=base_rollout.RolloutConfig(max_tokens_to_generate=CONFIG.max_new_tokens,max_prompt_length=CONFIG.rollout_prompt_len,temperature=1.0,
    top_p=CONFIG.top_p,top_k=CONFIG.top_k,eos_tokens=runtime_lib.qwen_stop_token_ids(processor),return_logprobs=True)
rc.seed=7
out=runtime_lib.generate_in_chunks(rollout,[prompt]*G,[image]*G,rc,1,0,host_config=CONFIG)
lens=[len(t) for t in out.tokens];a=int(np.argmax(lens));b=int(np.argmin(lens))
toks=[np.asarray(out.tokens[i],np.int32) for i in (a,b)];slps=[np.asarray(out.logprobs[i],np.float32) for i in (a,b)]
ptoks=np.asarray(out.left_padded_prompt_tokens,np.int32)[[a,b]]
log(event='rollout',lens=lens,chosen=[a,b],terminated=[bool(out.terminated[i]) for i in (a,b)])
json.dump(dict(rank=rank,prompt=prompt,completion_a=toks[0].tolist(),completion_b=toks[1].tolist(),prompt_tokens=ptoks.tolist(),
    sampler_logps_a=slps[0].tolist(),sampler_logps_b=slps[1].tolist()),open(f'{OUT}/rows-rank{rank}.json','w'))
image.convert('RGB').save(f'{OUT}/image-rank{rank}.png')
del rollout,rmodel,out;gc.collect();jax.clear_caches()
# ---- buckets (cross-host)
P=CONFIG.rollout_prompt_len
req=(P+len(toks[0]),P+len(toks[1]))
_,(bucket_a,bucket_b)=runtime_lib.resolve_global_sequence_length_buckets(req,BUCKETS)
bucket_b_next=bucket_b+1024 if bucket_b<5120 else None
bucket_2=max(bucket_a,bucket_b)
log(event='buckets',a=bucket_a,b=bucket_b,b_next=bucket_b_next,mb2=bucket_2)
def enc(idx,bucket,tag):
    e=data_lib.build_exact_trajectory(processor,[prompt]*len(idx),[image]*len(idx),ptoks[idx],[toks[i] for i in idx],vcfg=cfg.vision_config,max_seq_len=bucket)
    tgt=runtime_lib.resolve_process_actor_vision_targets([e],config=CONFIG,phase=f'c2_{tag}',max_patches=CONFIG.forced_vision_length,max_windows=CONFIG.forced_vision_windows,max_hw=CONFIG.forced_vision_hw,spatial_merge_size=cfg.vision_config.spatial_merge_size)[0]
    return e,tgt
def align(e,idx,lps):return data_lib.validate_and_align_behavior_logps([toks[i] for i in idx],[lps[i] for i in idx],e.completion_mask)
# ---- reference mode
_compute_view=training.compute_view;_splash=vision_lib._splash_vision_attention
VIS=[m for _,m in nnx.iter_graph(model.visual) if isinstance(m,nnx.Module) and hasattr(m,'dtype')]
def dense_vision_attention(q,k,v,cu_seqlens,*,scale,data_axis=None,interpret=False):
    seg=vision_lib._segment_ids_from_cu_seqlens(cu_seqlens,q.shape[-2])
    qf,kf,vf=(x.astype(jnp.float32) for x in (q,k,v))
    sc=jnp.einsum('...hqd,...hkd->...hqk',qf,kf,precision='highest')*scale
    same=seg[...,None,:,None]==seg[...,None,None,:]
    w=jax.nn.softmax(jnp.where(same,sc,-jnp.inf),axis=-1)
    return jnp.einsum('...hqk,...hkd->...hqd',w,vf,precision='highest').astype(q.dtype)
AUDIT=set()
for cls,name in ((vision_lib.VisionPatchMerger,'vmerge'),(model_lib.DecoderLayer,'dlayer'),(vision_lib.VisionAttention,'vattn')):
    orig=cls.__call__
    def wrapped(self,*a_,__o=orig,__n=name,**k_):
        o=__o(self,*a_,**k_);x=o[1] if isinstance(o,tuple) and __n=='dlayer' else o
        if REF[0]:AUDIT.add((__n,str(x.dtype)))
        return o
    cls.__call__=wrapped
REF=[False]
class Ref:
    def __enter__(self):
        REF[0]=True;training.compute_view=lambda m:m;vision_lib._splash_vision_attention=dense_vision_attention
        self.saved=[(c,c.param_dtype) for c in cfgs.values()]
        for c in cfgs.values():c.param_dtype=jnp.float32
        for m in VIS:
            try:m.dtype=jnp.float32
            except Exception:pass
        jax.clear_caches();self.p=jax.default_matmul_precision('highest');self.p.__enter__()
    def __exit__(self,*x):
        self.p.__exit__(*x);REF[0]=False;training.compute_view=_compute_view;vision_lib._splash_vision_attention=_splash
        for c,d in self.saved:c.param_dtype=d
        for m in VIS:
            try:m.dtype=jnp.bfloat16
            except Exception:pass
        jax.clear_caches()
def inputs(e,tgt,f32):
    kw=runner._global_actor_model_inputs(mesh,e,tgt)
    if f32:
        assert np.asarray(e.vision_grid.row_token_counts).size==1
        pv,vg=vision_lib.pad_vision_inputs(e.pixel_values,e.vision_grid,target_patches=tgt[0],target_windows=tgt[1],target_hw=tgt[2])
        kw['pixel_values'],kw['vision_grid']=runtime_lib.make_process_global_vision_inputs(mesh,pv,vg,spatial_merge_size=2,dtype=jnp.float32)
    return kw
def logps(e,tgt,f32=False):
    lp=local_rows(training.logps_step(model,**inputs(e,tgt,f32)))
    m=np.asarray(e.completion_mask).astype(bool)[:,1:]
    return [lp[r][m[r]] for r in range(lp.shape[0])]
CLIP=('metric_clip_low_count','metric_clip_high_count','metric_token_count','metric_ratio_sum','metric_ratio_min','metric_ratio_max')
def grads(micros,f32=False):
    acc=None;clip={}
    scales=runtime_lib.global_completion_microbatch_loss_scales([e.completion_mask for e,_,_,_ in micros],'token-mean')
    for (e,old,tgt,adv),sc in zip(micros,scales):
        kw={**inputs(e,tgt,f32),**runner._global_actor_loss_inputs(mesh,e,np.asarray(adv,np.float32))}
        kw['old_per_token_logps']=runtime_lib.make_process_global_array(mesh,old,batch_axis=0,dtype=np.float32)
        _,aux,acc=training.completion_grad_accumulate_step(model,acc,loss_scale=jnp.asarray(sc,jnp.float32),**kw,**STATIC)
        for k in CLIP:
            if k in aux:
                v=float(aux[k]);clip[k]=min(clip.get(k,v),v) if k.endswith('_min') else max(clip.get(k,v),v) if k.endswith('_max') else clip.get(k,0.0)+v
    if 'metric_token_count' in clip:clip['clip_frac']=(clip.get('metric_clip_low_count',0)+clip.get('metric_clip_high_count',0))/max(clip['metric_token_count'],1)
    return acc,clip
@jax.jit
def tdot(x,y):return sum(jnp.vdot(p.astype(jnp.float32),q.astype(jnp.float32)) for p,q in zip(jax.tree.leaves(x),jax.tree.leaves(y)))
def cmp(g,ref):
    d=float(tdot(g,ref));ng=float(jnp.sqrt(tdot(g,g)));nr=float(jnp.sqrt(tdot(ref,ref)))
    return dict(rel=round(rel(g,ref),5),cos=round(d/(ng*nr),6),norm_ratio=round(ng/nr,5))
def st(x,y):d=np.abs(np.asarray(x,np.float64)-np.asarray(y,np.float64));return dict(mean=round(float(d.mean()),5),p99=round(float(np.quantile(d,0.99)),4),max=round(float(d.max()),4),n=int(d.size))
tok=processor.tokenizer
with mesh:
    E={'a':enc([0],bucket_a,'a'),'b':enc([1],bucket_b,'b'),'ab':enc([0,1],bucket_2,'ab')}
    if bucket_b_next:E['b_next']=enc([1],bucket_b_next,'bnext')
    with Ref():
        Ra=logps(*E['a'],f32=True)[0];Rb=logps(*E['b'],f32=True)[0]
    log(event='dtype-audit',seen=sorted(AUDIT))
    La=logps(*E['a'])[0];Lb=logps(*E['b'])[0];L2=logps(*E['ab']);Lbn=logps(*E['b_next'])[0] if bucket_b_next else None
    model_lib.LOGITS_F32=False;jax.clear_caches();Na=logps(*E['a'])[0];Nb=logps(*E['b'])[0];model_lib.LOGITS_F32=True;jax.clear_caches()
    res=dict(mb1_vs_ref=[st(La,Ra),st(Lb,Rb)],mb2_vs_ref=[st(L2[0],Ra),st(L2[1],Rb)],mb2_vs_mb1=[st(L2[0],La),st(L2[1],Lb)],
             mb1_bf16logits_vs_ref=[st(Na,Ra),st(Nb,Rb)],sampler_vs_ref=[st(slps[0],Ra),st(slps[1],Rb)],sampler_vs_mb1=[st(slps[0],La),st(slps[1],Lb)])
    if bucket_b_next:res.update(b_next_vs_ref=st(Lbn,Rb),b_next_vs_b=st(Lbn,Lb))
    log(event='logps',**res,mean_ref_logp=[round(float(Ra.mean()),4),round(float(Rb.mean()),4)])
    worst=[];
    for name,L,Rr,t in (('a',La,Ra,toks[0]),('b',Lb,Rb,toks[1])):
        for p in np.argsort(-np.abs(L-Rr))[:4]:
            worst.append(dict(row=name,pos=int(p),tok=tok.decode([int(t[p])]),ref=round(float(Rr[p]),3),mb1=round(float(L[p]),3),sampler=round(float((slps[0] if name=='a' else slps[1])[p]),3)))
    log(event='worst-tokens',rows=worst)
    d=json.load(open(f'{OUT}/rows-rank{rank}.json'))
    d.update(ref_logps_a=Ra.tolist(),ref_logps_b=Rb.tolist(),mb1_logps_a=La.tolist(),mb1_logps_b=Lb.tolist(),mb2_logps_a=L2[0].tolist(),mb2_logps_b=L2[1].tolist())
    json.dump(d,open(f'{OUT}/rows-rank{rank}.json','w'))
    ADV=(1.0,-0.7)
    # B: ratio-1 (old = own logps)
    with Ref():
        g_ref,c_ref=grads([(E['a'][0],align(E['a'][0],[0],[Ra,Rb]),E['a'][1],[ADV[0]]),(E['b'][0],align(E['b'][0],[1],[Ra,Rb]),E['b'][1],[ADV[1]])],f32=True)
    g1,c1=grads([(E['a'][0],align(E['a'][0],[0],[La,Lb]),E['a'][1],[ADV[0]]),(E['b'][0],align(E['b'][0],[1],[La,Lb]),E['b'][1],[ADV[1]])])
    g2,c2=grads([(E['ab'][0],align(E['ab'][0],[0,1],[L2[0],L2[1]]),E['ab'][1],list(ADV))])
    B=dict(mb1=cmp(g1,g_ref),mb2=cmp(g2,g_ref),mb2_vs_mb1=cmp(g2,g1),clip=dict(ref=c_ref,mb1=c1,mb2=c2))
    del g2
    if bucket_b_next:
        gn,cn=grads([(E['a'][0],align(E['a'][0],[0],[La,Lbn]),E['a'][1],[ADV[0]]),(E['b_next'][0],align(E['b_next'][0],[1],[La,Lbn]),E['b_next'][1],[ADV[1]])])
        B.update(b_next=cmp(gn,g_ref),b_next_vs_mb1=cmp(gn,g1));del gn
    log(event='grads-ratio1',**B);del g_ref,g1
    # C: realistic (old = sampler logps)
    S=[slps[0],slps[1]]
    with Ref():
        h_ref,d_ref=grads([(E['a'][0],align(E['a'][0],[0],S),E['a'][1],[ADV[0]]),(E['b'][0],align(E['b'][0],[1],S),E['b'][1],[ADV[1]])],f32=True)
    h1,d1=grads([(E['a'][0],align(E['a'][0],[0],S),E['a'][1],[ADV[0]]),(E['b'][0],align(E['b'][0],[1],S),E['b'][1],[ADV[1]])])
    h2,d2=grads([(E['ab'][0],align(E['ab'][0],[0,1],S),E['ab'][1],list(ADV))])
    log(event='grads-sampler-old',mb1=cmp(h1,h_ref),mb2=cmp(h2,h_ref),mb2_vs_mb1=cmp(h2,h1),clip=dict(ref=d_ref,mb1=d1,mb2=d2))
log(event='done')
