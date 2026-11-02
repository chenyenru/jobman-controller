"""[grouped decode TPU check] generate_group == per-chunk generation with the same per-row seeds?

Production rollout layout (fsdp4/host, cache 5120, prompt 1024, 4096 new tokens, T=1, real stop tokens, shared_cond KV
write), real Geo3K prompts x 8 generations, two 64-row chunks per host. (a) each chunk alone via rollout.generate with
row_seeds; (b) both via rollout.generate_group. Compares tokens (identical rows, first divergence) and logprobs.
"""
import copy,dataclasses,gc,json,logging,os,sys,time
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s %(message)s')
from pathlib import Path
R=Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
import jax,jax.numpy as jnp,numpy as np
from qwen3vl.grpo import data,runtime
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib,params as params_lib,sampler as sampler_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.utils import load_processor
from tunix.rl.rollout import base_rollout

batches=[64]
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false',
  '--set','runtime.run_id=qwen3vl-8b-geo3k-group-check'])
runtime.initialize_jax(rollout_engine='vanilla')
rank=jax.process_index()
log=lambda **kw:print('BENCH '+json.dumps(dict(rank=rank,at=round(time.time(),3),**kw)),flush=True)
assert model_lib.KV_WRITE_MODE=='shared_cond',model_lib.KV_WRITE_MODE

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
rollout_config=base_rollout.RolloutConfig(max_tokens_to_generate=1024,max_prompt_length=CONFIG.rollout_prompt_len,
  temperature=CONFIG.temperature,top_p=CONFIG.top_p,top_k=CONFIG.top_k,eos_tokens=None,return_logprobs=True)
G=CONFIG.num_generations
order=json.loads(Path('/home/rebecca/geo3k-8b-v5p64-20261009/train-order-240.json').read_text());ds=data._load_hf_dataset(CONFIG.dataset_id,'train')
NP=2*max(batches)//G
prompts=[];images=[]
for local in range(NP):
    row=data.PrepareGeo3K().map(dict(ds[order[rank*NP+local]]))
    p=data.apply_chat_template(processor,row['question'],CONFIG.system_prompt)
    prompts+=[p]*G;images+=[row['image']]*G

def chip_memory():
    s=[d.memory_stats() or {} for d in jax.local_devices()]
    return dict(in_use_gib=round(max(x.get('bytes_in_use',0) for x in s)/2**30,2),peak_gib=round(max(x.get('peak_bytes_in_use',0) for x in s)/2**30,2))

t=time.time();mesh=runtime.make_local_rollout_mesh(True)
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,rcfg,mesh=mesh,dtype=jnp.bfloat16)
log(event='loaded',mesh=str(mesh.devices.shape),load_sec=round(time.time()-t,1),memory=chip_memory())
rollout_config.eos_tokens=runtime.qwen_stop_token_ids(processor)
rollout=qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(model=model,processor=processor,cache_config_or_size=CONFIG.rollout_cache_size,
    forced_vision_length=CONFIG.forced_vision_length,forced_vision_windows=CONFIG.forced_vision_windows,forced_vision_hw=CONFIG.forced_vision_hw)
B=64;chunks=[(prompts[i*B:(i+1)*B],images[i*B:(i+1)*B]) for i in range(2)]
def cfg_for(i):
    c=copy.copy(rollout_config);c.seed=4242*1000+i;return c
alone=[];t=time.time()
for i,(p,im) in enumerate(chunks):
    c=cfg_for(i);alone.append(rollout.generate(prompts=p,rollout_config=c,images=im,row_seeds=rollout.row_seeds(c.seed,B)))
alone_sec=time.time()-t;t=time.time()
group=rollout.generate_group([dict(prompts=p,rollout_config=cfg_for(i),images=im,row_seeds=rollout.row_seeds(cfg_for(i).seed,B),vision_target=None) for i,(p,im) in enumerate(chunks)])
group_sec=time.time()-t
same=0;first=[];dl=[];lens=[]
for a,g in zip(alone,group):
    for ta,tg,la,lg in zip(a.tokens,g.tokens,a.logprobs,g.logprobs):
        ta,tg=list(ta),list(tg);lens.append(len(ta));same+=ta==tg
        first.append(next((k for k,(x,y) in enumerate(zip(ta,tg)) if x!=y),None if len(ta)==len(tg) else min(len(ta),len(tg))))
        n=min(len(la),len(lg));k=first[-1] if first[-1] is not None else n
        if k:dl.append(np.abs(np.asarray(la[:k])-np.asarray(lg[:k])))
d=np.concatenate(dl)
log(event='group-compare',identical_rows=same,rows=len(lens),alone_sec=round(alone_sec,1),group_sec=round(group_sec,1),
    mean_len=round(float(np.mean(lens)),1),max_len=max(lens),truncated=sum(l>=4096 for l in lens),
    divergences=[f for f in first if f is not None][:20],max_abs_dlogp_common=float(d.max()),mean_abs_dlogp_common=float(d.mean()))
log(event='done')
