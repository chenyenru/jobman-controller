"""[grouped decode check v2] C7 per review 2: full 4096-token decode, post-merge-only statistics, permuted control.

Production rollout layout, two 64-row chunks per host (real Geo3K prompts x 8, T=1, real stop tokens, per-row seeds).
(a) each chunk alone; (b) both grouped (merge steps recorded); (c) control: chunk 0 alone with its rows in reverse
order (same per-row seeds, no merge) -> isolates batch-slot numerics. For rows that sit in a merged batch, logps are
compared only on tokens decoded after the merge and before the first divergence.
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
  '--set','runtime.run_id=qwen3vl-8b-geo3k-group-check2'])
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
rollout_config=base_rollout.RolloutConfig(max_tokens_to_generate=CONFIG.max_new_tokens,max_prompt_length=CONFIG.rollout_prompt_len,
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
MERGE_STEPS=[]
_orig_merge=sampler_lib.Qwen3VLSampler._merge_states
def _rec(self,into,other,take,src):
    MERGE_STEPS.append(int(into.decoding_step));return _orig_merge(self,into,other,take,src)
sampler_lib.Qwen3VLSampler._merge_states=_rec
B=64;chunks=[(prompts[i*B:(i+1)*B],images[i*B:(i+1)*B]) for i in range(2)]
def cfg_for(i):
    c=copy.copy(rollout_config);c.seed=4343*1000+i;return c
seeds=[rollout.row_seeds(cfg_for(i).seed,B) for i in range(2)]
t=time.time();alone=[rollout.generate(prompts=p,rollout_config=cfg_for(i),images=im,row_seeds=seeds[i]) for i,(p,im) in enumerate(chunks)];alone_sec=time.time()-t
perm=list(range(B))[::-1];p0,im0=chunks[0]
ctrl=rollout.generate(prompts=[p0[j] for j in perm],rollout_config=cfg_for(0),images=[im0[j] for j in perm],row_seeds=[seeds[0][j] for j in perm])
MERGE_STEPS.clear();t=time.time()
group=rollout.generate_group([dict(prompts=p,rollout_config=cfg_for(i),images=im,row_seeds=seeds[i],vision_target=None) for i,(p,im) in enumerate(chunks)])
group_sec=time.time()-t
PL=CONFIG.rollout_prompt_len;merge_pos=[m-PL for m in MERGE_STEPS]  # completion index of each merge
def compare(A,Bo,start=0):
    same=0;first=[];diffs=[]
    for ta,tb,la,lb in zip(A.tokens,Bo.tokens,A.logprobs,Bo.logprobs):
        ta,tb=list(ta),list(tb);same+=ta==tb
        k=next((i for i,(x,y) in enumerate(zip(ta,tb)) if x!=y),None if len(ta)==len(tb) else min(len(ta),len(tb)))
        first.append(k);end=len(ta) if k is None else k
        if end>start:diffs.append(np.abs(np.asarray(la[start:end])-np.asarray(lb[start:end])))
    d=np.concatenate(diffs) if diffs else np.zeros(1)
    return dict(identical_rows=same,rows=len(A.tokens),divergence_positions=sorted(f for f in first if f is not None)[:20],
                dlogp_mean=float(d.mean()),dlogp_p99=float(np.quantile(d,0.99)),dlogp_max=float(d.max()),tokens_compared=int(d.size))
ctrl_back=type(ctrl)(text=[ctrl.text[perm.index(j)] for j in range(B)],logits=None,tokens=[ctrl.tokens[perm.index(j)] for j in range(B)],
    left_padded_prompt_tokens=ctrl.left_padded_prompt_tokens,logprobs=[ctrl.logprobs[perm.index(j)] for j in range(B)],prompt_seq_len=ctrl.prompt_seq_len,terminated=ctrl.terminated)
first_merge=min(merge_pos) if merge_pos else None
res=dict(merges=len(MERGE_STEPS),merge_completion_positions=merge_pos,alone_sec=round(alone_sec,1),group_sec=round(group_sec,1),
    lens=[len(x) for a in alone for x in a.tokens][:8],truncated=sum(len(x)>=CONFIG.max_new_tokens for a in alone for x in a.tokens),
    grouped_vs_alone_all=[compare(alone[i],group[i]) for i in range(2)],
    grouped_vs_alone_post_merge=[compare(alone[i],group[i],start=first_merge) for i in range(2)] if first_merge is not None else None,
    permuted_control_vs_alone=compare(alone[0],ctrl_back))
log(event='group-compare2',**res)
log(event='done')
