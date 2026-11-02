"""[C4 + CB] analysis/c4/bench_c4.py extended (review 6, Codex #2/#3): after today vs candidate (64 rows/host), production-size
384 rows/host (48 prompts x 8, 6 chunks) sampled by grouped decode and by continuous batching (same chunk/row seeds, frozen
weights), each scored against the trainer's teacher-forced logps on EVERY token (no prefix/survivorship selection), with
CB breakdowns by admission group (fresh slots 0-7 vs reused 8-23) and by token position (late positions: ring wrap and
compactions).

Original: [C4] Rollout-sampler vs trainer per-token logps, today's production numerics vs the candidate, matched setup.

Per host: 8 Geo3K train prompts x 8 generations = 64 rows, production rollout (local fsdp4, T=1, 4096 tokens, real stops).
Settings, each sampling its own 64 rows with the same per-row seeds:
  today     = bf16 LM-head logits in sampler and trainer, trainer micro-batch 1
  candidate = QWEN3VL_LOGITS_F32 in sampler and trainer, trainer micro-batch 2
Trainer logps at bucket 5120 for every row (padding is inert, correctness2/3). Reports per-token |sampler - trainer|
quantiles, the fraction of tokens whose ratio exp(trainer - sampler) leaves the PPO clip range [0.8, 1.28], and the
worst tokens with context and a repetition score (fraction of the previous 64 tokens' 4-grams seen earlier in the row).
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
  '--set','checkpoint.disabled=true','--set','runtime.run_id=qwen3vl-v3-c4cb'])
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
OUT=R+'/analysis/c4cb'
os.makedirs(OUT,exist_ok=True)
from qwen3vl.rollout import qwen3vl_vanilla_rollout as _rl
ds=data_lib._load_hf_dataset(CONFIG.dataset_id,'train')
order=json.loads(open(f'{R}/train-order-v2-240.json').read()) if os.path.exists(f'{R}/train-order-v2-240.json') else None
idxs=[(order[i] if isinstance(order,list) and isinstance(order[i],int) else i) for i in range(300+rank*8,300+rank*8+8)]
rows=[data_lib.PrepareGeo3K().map(dict(ds[int(i)])) for i in idxs]
G=8;prompts=[];images=[]
for r in rows:
    p=data_lib.apply_chat_template(processor,r['question'],CONFIG.system_prompt);prompts+=[p]*G;images+=[r['image']]*G
B=len(prompts)
rmesh=runtime_lib.make_local_rollout_mesh(True)
rcfg=dataclasses.replace(cfg,remat_config=model_lib.RematConfig.NONE)
rmodel=params_lib.create_model_from_safe_tensors(CONFIG.model_id,rcfg,mesh=rmesh,dtype=jnp.bfloat16)
rollout=qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(model=rmodel,processor=processor,cache_config_or_size=CONFIG.rollout_cache_size,
    forced_vision_length=CONFIG.forced_vision_length,forced_vision_windows=CONFIG.forced_vision_windows,forced_vision_hw=CONFIG.forced_vision_hw)
rc=base_rollout.RolloutConfig(max_tokens_to_generate=CONFIG.max_new_tokens,max_prompt_length=CONFIG.rollout_prompt_len,temperature=1.0,
    top_p=CONFIG.top_p,top_k=CONFIG.top_k,eos_tokens=runtime_lib.qwen_stop_token_ids(processor),return_logprobs=True)
rc.seed=11;row_seeds=rollout.row_seeds(rc.seed,B)
def rep_score(t,p,w=64):
    lo=max(0,p-w);seen=set(tuple(t[i:i+4]) for i in range(0,max(0,lo-3)))
    win=[tuple(t[i:i+4]) for i in range(lo,max(lo,p-3))]
    return round(sum(g in seen for g in win)/max(len(win),1),3)
tok=processor.tokenizer
def enc(idx,tag):
    e=data_lib.build_exact_trajectory(processor,[prompts[i] for i in idx],[images[i] for i in idx],ptoks[idx],[toks[i] for i in idx],vcfg=cfg.vision_config,max_seq_len=5120)
    tgt=runtime_lib.resolve_process_actor_vision_targets([e],config=CONFIG,phase=f'c4_{tag}',max_patches=CONFIG.forced_vision_length,max_windows=CONFIG.forced_vision_windows,max_hw=CONFIG.forced_vision_hw,spatial_merge_size=cfg.vision_config.spatial_merge_size)[0]
    return e,tgt
def trainer_logps(idx,tag):
    e,tgt=enc(idx,tag)
    lp=local_rows(training.logps_step(model,**runner._global_actor_model_inputs(mesh,e,tgt)))
    m=np.asarray(e.completion_mask).astype(bool)[:,1:]
    return [lp[r][m[r]] for r in range(lp.shape[0])]
# Generation runs on the host-local rollout mesh: outside the actor-mesh context (inside it, the rollout's sharding
# constraints resolve against the 32-chip actor mesh -> incompatible devices). Trainer logps inside it.
if True:
  for setting,f32,mb in (('today',False,1),('candidate',True,2)):
    model_lib.LOGITS_F32=f32;jax.clear_caches()
    out=rollout.generate(prompts=prompts,rollout_config=copy.copy(rc),images=images,row_seeds=row_seeds)
    toks=[np.asarray(t,np.int32) for t in out.tokens];slps=[np.asarray(x,np.float32) for x in out.logprobs]
    ptoks=np.asarray(out.left_padded_prompt_tokens,np.int32)
    tl=[]
    with mesh:
      for k in range(0,B,mb):tl+=trainer_logps(list(range(k,k+mb)),f'{setting}_{k}')
    d=np.concatenate([t-s for t,s in zip(tl,slps)]);ad=np.abs(d)
    clip_out=float(np.mean((d<np.log(0.8))|(d>np.log(1.28))))
    worst=[]
    flat=[(r,p) for r in range(B) for p in range(len(toks[r]))]
    for j in np.argsort(-ad)[:10]:
        r,p=flat[j];t=toks[r]
        worst.append(dict(row=r,pos=p,len=len(t),tok=tok.decode([int(t[p])]),prev=tok.decode([int(x) for x in t[max(0,p-8):p]]),
            sampler=round(float(slps[r][p]),3),trainer=round(float(tl[r][p]),3),rep=rep_score(list(map(int,t)),p)))
    q=lambda x:round(float(np.quantile(ad,x)),4)
    log(event='c4',setting=setting,tokens=int(ad.size),rows=B,truncated=sum(len(t)>=CONFIG.max_new_tokens for t in toks),
        mean=round(float(ad.mean()),5),p99=q(0.99),p999=q(0.999),p9999=q(0.9999),max=round(float(ad.max()),4),
        frac_outside_clip=clip_out,ratio_min=round(float(np.exp(d.min())),4),ratio_max=round(float(np.exp(d.max())),4),worst=worst)

assert runtime_lib.DECODE_CB_SLOTS>0 and runtime_lib.DECODE_GROUP==2
idx2=[(order[i] if isinstance(order,list) and isinstance(order[i],int) else i) for i in range(600+rank*48,600+rank*48+48)]
rows2=[data_lib.PrepareGeo3K().map(dict(ds[int(i)])) for i in idx2]
P2=[];I2=[]
for r in rows2:
    p=data_lib.apply_chat_template(processor,r['question'],CONFIG.system_prompt);P2+=[p]*G;I2+=[r['image']]*G
B2=len(P2)
def trainer_logps2(idx,tag,toks2,ptoks2):
    e=data_lib.build_exact_trajectory(processor,[P2[i] for i in idx],[I2[i] for i in idx],ptoks2[idx],[toks2[i] for i in idx],vcfg=cfg.vision_config,max_seq_len=5120)
    tgt=runtime_lib.resolve_process_actor_vision_targets([e],config=CONFIG,phase=f'c4cb_{tag}',max_patches=CONFIG.forced_vision_length,max_windows=CONFIG.forced_vision_windows,max_hw=CONFIG.forced_vision_hw,spatial_merge_size=cfg.vision_config.spatial_merge_size)[0]
    lp=local_rows(training.logps_step(model,**runner._global_actor_model_inputs(mesh,e,tgt)))
    m=np.asarray(e.completion_mask).astype(bool)[:,1:]
    return [lp[r][m[r]] for r in range(lp.shape[0])]
def stats(d):
    ad=np.abs(d)
    if not ad.size:return None
    q=lambda x:round(float(np.quantile(ad,x)),4)
    return dict(tokens=int(ad.size),mean=round(float(ad.mean()),5),rms=round(float(np.sqrt(np.mean(d*d))),5),p99=q(0.99),p999=q(0.999),max=round(float(ad.max()),4),
                frac_outside_clip=float(np.mean((d<np.log(0.8))|(d>np.log(1.28)))))
model_lib.LOGITS_F32=True;jax.clear_caches()
if True:  # generation outside the actor mesh (see above); trainer logps inside it
  for run_id,setting in ((901,'grouped'),(902,'cb')):
    rc2=copy.copy(rc);rc2.seed=13
    t=time.time()
    out=runtime_lib.generate_in_chunks(rollout,P2,I2,rc2,6,run_id,host_config=CONFIG,continuous=(setting=='cb'))
    gen_sec=time.time()-t
    toks2=[np.asarray(x,np.int32) for x in out.tokens];slps2=[np.asarray(x,np.float32) for x in out.logprobs]
    ptoks2=np.asarray(out.left_padded_prompt_tokens,np.int32)
    tl2=[]
    with mesh:
      for k in range(0,B2,2):tl2+=trainer_logps2([k,k+1],f'{setting}_{k}',toks2,ptoks2)
    diffs=[t_-s_ for t_,s_ in zip(tl2,slps2)]
    assert all(len(a)==len(b) for a,b in zip(tl2,slps2))
    subsets={'all':lambda r,p:True,'groups0-7':lambda r,p:r//16<8,'groups8-23':lambda r,p:r//16>=8,
             'pos<1024':lambda r,p:p<1024,'pos1024-2047':lambda r,p:1024<=p<2048,'pos2048-3071':lambda r,p:2048<=p<3072,'pos>=3072':lambda r,p:p>=3072}
    res={}
    for name,f in subsets.items():
        sel=[d[p] for r,d in enumerate(diffs) for p in range(len(d)) if f(r,p)]
        res[name]=stats(np.asarray(sel,np.float64))
    np.save(f'{OUT}/diffs-{setting}-rank{rank}.npy',np.asarray([np.concatenate([[len(d)],d]) for d in diffs],dtype=object),allow_pickle=True)
    log(event='c4cb',setting=setting,rows=B2,gen_sec=round(gen_sec,1),truncated=sum(len(x)>=CONFIG.max_new_tokens for x in toks2),
        mean_len=round(float(np.mean([len(x) for x in toks2])),1),subsets=res,mem=mem())
log(event='done')
