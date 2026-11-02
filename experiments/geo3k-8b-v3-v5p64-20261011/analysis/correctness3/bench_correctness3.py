"""[correctness v3] Review-3 items: exact on-policy gradients (old_per_token_logps=None -> ratio exactly 1), fp32 and
bf16 controls, row-isolated bucket comparisons incl. bucket 2048, per-parameter-group gradient error breakdown.

Rows: the real sampled completions dumped by correctness2 (rows-rank<r>.json/image-rank<r>.png on every worker):
row a (longest), row b (shortest), row c = row b's first min(len,900) completion tokens (fits bucket 2048).
Reference = correctness2 Ref (fp32 params, f32 param_dtype, f32 vision incl. dense attention, f32 pixels, highest).
bf16 variants use QWEN3VL_LOGITS_F32=1 and gradients sharded like params. Advantages a=+1.0, b=-0.7, c=-0.7.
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
  '--set','checkpoint.disabled=true','--set','runtime.run_id=qwen3vl-v3-correctness3'])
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
OUT=R+'/analysis/correctness3';ROWS=R+'/analysis/correctness2'
os.makedirs(OUT,exist_ok=True)
assert model_lib.LOGITS_F32, 'run with QWEN3VL_LOGITS_F32=1'
from PIL import Image
assert model_lib.LOGITS_F32
BUCKETS=(2048,3072,4096,5120)
d=json.load(open(f'{ROWS}/rows-rank{rank}.json'));image=Image.open(f'{ROWS}/image-rank{rank}.png')
prompt=d['prompt'];ptoks2=np.asarray(d['prompt_tokens'],np.int32)
toks=[np.asarray(d['completion_a'],np.int32),np.asarray(d['completion_b'],np.int32)]
toks.append(toks[1][:min(len(toks[1]),900)])
ptoks=np.concatenate([ptoks2,ptoks2[1:2]],0)  # row c uses row b's prompt
P=CONFIG.rollout_prompt_len
_,(bucket_a,bucket_b,bucket_c)=runtime_lib.resolve_global_sequence_length_buckets(tuple(P+len(t) for t in toks),BUCKETS)
bucket_b_next=bucket_b+1024 if bucket_b<5120 else None;bucket_c_next=bucket_c+1024
log(event='buckets',a=bucket_a,b=bucket_b,b_next=bucket_b_next,c=bucket_c,c_next=bucket_c_next,lens=[len(t) for t in toks])
def enc(idx,bucket,tag):
    e=data_lib.build_exact_trajectory(processor,[prompt]*len(idx),[image]*len(idx),ptoks[idx],[toks[i] for i in idx],vcfg=cfg.vision_config,max_seq_len=bucket)
    tgt=runtime_lib.resolve_process_actor_vision_targets([e],config=CONFIG,phase=f'c3_{tag}',max_patches=CONFIG.forced_vision_length,max_windows=CONFIG.forced_vision_windows,max_hw=CONFIG.forced_vision_hw,spatial_merge_size=cfg.vision_config.spatial_merge_size)[0]
    return e,tgt
_compute_view=training.compute_view;_splash=vision_lib._splash_vision_attention
VIS=[m for _,m in nnx.iter_graph(model.visual) if isinstance(m,nnx.Module) and hasattr(m,'dtype')]
def dense_vision_attention(q,k,v,cu_seqlens,*,scale,data_axis=None,interpret=False):
    seg=vision_lib._segment_ids_from_cu_seqlens(cu_seqlens,q.shape[-2])
    qf,kf,vf=(x.astype(jnp.float32) for x in (q,k,v))
    sc=jnp.einsum('...hqd,...hkd->...hqk',qf,kf,precision='highest')*scale
    same=seg[...,None,:,None]==seg[...,None,None,:]
    w=jax.nn.softmax(jnp.where(same,sc,-jnp.inf),axis=-1)
    return jnp.einsum('...hqk,...hkd->...hqd',w,vf,precision='highest').astype(q.dtype)
class Ref:
    def __enter__(self):
        training.compute_view=lambda m:m;vision_lib._splash_vision_attention=dense_vision_attention
        self.saved=[(c,c.param_dtype) for c in cfgs.values()]
        for c in cfgs.values():c.param_dtype=jnp.float32
        for m in VIS:
            try:m.dtype=jnp.float32
            except Exception:pass
        jax.clear_caches();self.p=jax.default_matmul_precision('highest');self.p.__enter__()
    def __exit__(self,*x):
        self.p.__exit__(*x);training.compute_view=_compute_view;vision_lib._splash_vision_attention=_splash
        for c,dt in self.saved:c.param_dtype=dt
        for m in VIS:
            try:m.dtype=jnp.bfloat16
            except Exception:pass
        jax.clear_caches()
def inputs(e,tgt,f32):
    kw=runner._global_actor_model_inputs(mesh,e,tgt)
    if f32:
        multi=np.asarray(e.vision_grid.row_token_counts).size>1
        if multi:pv,vg=vision_lib.pad_vision_rows(e.pixel_values,e.vision_grid,target_patches=tgt[0],target_windows=tgt[1],target_hw=tgt[2],spatial_merge_size=2)
        else:pv,vg=vision_lib.pad_vision_inputs(e.pixel_values,e.vision_grid,target_patches=tgt[0],target_windows=tgt[1],target_hw=tgt[2])
        kw['pixel_values'],kw['vision_grid']=runtime_lib.make_process_global_vision_inputs(mesh,pv,vg,spatial_merge_size=2,dtype=jnp.float32,owned=multi)
    return kw
def logps(e,tgt,f32=False):
    lp=local_rows(training.logps_step(model,**inputs(e,tgt,f32)))
    m=np.asarray(e.completion_mask).astype(bool)[:,1:]
    return [lp[r][m[r]] for r in range(lp.shape[0])]
def grads(micros,f32=False):
    """micros: (encoded, tgt, advantages); old_per_token_logps=None -> exact ratio 1 (current logps detached)."""
    acc=None
    scales=runtime_lib.global_completion_microbatch_loss_scales([e.completion_mask for e,_,_ in micros],'token-mean')
    for (e,tgt,adv),sc in zip(micros,scales):
        kw={**inputs(e,tgt,f32),**runner._global_actor_loss_inputs(mesh,e,np.asarray(adv,np.float32))}
        _,_,acc=training.completion_grad_accumulate_step(model,acc,loss_scale=jnp.asarray(sc,jnp.float32),old_per_token_logps=None,**kw,**STATIC)
    return acc
@jax.jit
def tdot(x,y):return sum(jnp.vdot(p.astype(jnp.float32),q.astype(jnp.float32)) for p,q in zip(jax.tree.leaves(x),jax.tree.leaves(y)))
def cmp(g,ref):
    dd=float(tdot(g,ref));ng=float(jnp.sqrt(tdot(g,g)));nr=float(jnp.sqrt(tdot(ref,ref)))
    return dict(rel=round(rel(g,ref),5),cos=round(dd/(ng*nr),6),norm_ratio=round(ng/nr,5))
@jax.jit
def _sq(x,y):return jnp.sum(jnp.square(x.astype(jnp.float32)-y.astype(jnp.float32))),jnp.sum(jnp.square(y.astype(jnp.float32)))
def breakdown(g,ref):
    import re,collections
    acc=collections.defaultdict(lambda:[0.0,0.0])
    for (path,x),y in zip(jax.tree_util.tree_flatten_with_path(g)[0],jax.tree.leaves(ref)):
        k=jax.tree_util.keystr(path);m=re.search(r"layers'?\]?\[?'?(\d+)",k)
        grp=('layer%02d'%int(m.group(1))+('.attn' if 'attn' in k else '.mlp' if 'mlp' in k else '.norm')) if m and 'visual' not in k else ('visual' if 'visual' in k else k.split("'")[1] if "'" in k else k)
        a,b=_sq(x,y);acc[grp][0]+=float(a);acc[grp][1]+=float(b)
    tot=sum(v[1] for v in acc.values())
    return {k:dict(rel=round((v[0]/max(v[1],1e-30))**0.5,4),ref_share=round(v[1]/tot,4)) for k,v in sorted(acc.items())}
def st(x,y):dd=np.abs(np.asarray(x,np.float64)-np.asarray(y,np.float64));return dict(mean=round(float(dd.mean()),5),p99=round(float(np.quantile(dd,0.99)),4),max=round(float(dd.max()),4),n=int(dd.size))
with mesh:
    E={'a':enc([0],bucket_a,'a'),'b':enc([1],bucket_b,'b'),'ab':enc([0,1],max(bucket_a,bucket_b),'ab'),'c':enc([2],bucket_c,'c'),'c_next':enc([2],bucket_c_next,'cn')}
    if bucket_b_next:E['b_next']=enc([1],bucket_b_next,'bn')
    # logps for bucket-2048 coverage (row c)
    with Ref():Rc=logps(*E['c'],f32=True)[0]
    Lc=logps(*E['c'])[0];Lcn=logps(*E['c_next'])[0]
    log(event='logps-c',c_vs_ref=st(Lc,Rc),c_next_vs_ref=st(Lcn,Rc),c_next_vs_c=st(Lcn,Lc))
    A=(1.0,-0.7)
    with Ref():
        R1=grads([(E['a'][0],E['a'][1],[A[0]]),(E['b'][0],E['b'][1],[A[1]])],f32=True)
        R2=grads([(E['ab'][0],E['ab'][1],list(A))],f32=True)
        Rb=grads([(E['b'][0],E['b'][1],[A[1]])],f32=True)
        Rcg=grads([(E['c'][0],E['c'][1],[-0.7])],f32=True)
    log(event='ref-controls',ref_mb2_vs_ref_mb1=cmp(R2,R1));del R2
    G1=grads([(E['a'][0],E['a'][1],[A[0]]),(E['b'][0],E['b'][1],[A[1]])])
    G1b=grads([(E['a'][0],E['a'][1],[A[0]]),(E['b'][0],E['b'][1],[A[1]])])
    G2=grads([(E['ab'][0],E['ab'][1],list(A))])
    log(event='grads-exact-ratio1',mb1=cmp(G1,R1),mb1_repeat_vs_mb1=cmp(G1b,G1),mb2=cmp(G2,R1),mb2_vs_mb1=cmp(G2,G1));del G1b,G2
    log(event='breakdown-mb1',groups=breakdown(G1,R1));del G1
    gb=grads([(E['b'][0],E['b'][1],[A[1]])]);row=dict(b=cmp(gb,Rb))
    if bucket_b_next:
        gbn=grads([(E['b_next'][0],E['b_next'][1],[A[1]])]);row.update(b_next=cmp(gbn,Rb),b_next_vs_b=cmp(gbn,gb));del gbn
    gc=grads([(E['c'][0],E['c'][1],[-0.7])]);gcn=grads([(E['c_next'][0],E['c_next'][1],[-0.7])])
    row.update(c_2048=cmp(gc,Rcg),c_3072=cmp(gcn,Rcg),c_3072_vs_2048=cmp(gcn,gc))
    log(event='grads-row-isolated',**row)
log(event='done')
