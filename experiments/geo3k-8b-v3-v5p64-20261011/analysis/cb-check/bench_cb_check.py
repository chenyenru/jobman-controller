"""Continuous batching (dev-opt4, QWEN3VL_DECODE_CB_*) vs today's grouped decode (QWEN3VL_DECODE_GROUP=2) on the
production rollout: per host 48 real Geo3K train prompts x 8 = 384 rows in 6 chunks of 64, T=1, real stop tokens,
4096 new tokens, per-row seeds from the same chunk seeds. Order: grouped(seed A), CB(seed A), grouped(seed B), CB(seed B).
Seed A pair: row-level comparison (same row seeds; numerics differ only through batch composition, as in group-check2).
Seed B pair: warm wall time of each path (the A runs include compiles). Writes only logs/ and this directory.
usage: bench_cb_check.py
"""
import copy,gc,json,logging,os,sys,time
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s %(message)s')
from pathlib import Path
R=Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
import jax,jax.numpy as jnp,numpy as np
from qwen3vl.grpo import data,runtime
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib,params as params_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.utils import load_processor
from tunix.rl.rollout import base_rollout
import dataclasses
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false','--set','runtime.run_id=qwen3vl-8b-geo3k-cb-check'])
runtime.initialize_jax(rollout_engine='vanilla')
rank=jax.process_index()
log=lambda **kw:print('BENCH '+json.dumps(dict(rank=rank,at=round(time.time(),3),**kw)),flush=True)
assert model_lib.KV_WRITE_MODE=='shared_cond' and runtime.DECODE_GROUP==2 and runtime.DECODE_CB_SLOTS>0
log(event='config',cb=dict(slots=runtime.DECODE_CB_SLOTS,admit=runtime.DECODE_CB_ADMIT,segment=runtime.DECODE_CB_SEGMENT,min_slots=runtime.DECODE_CB_MIN_SLOTS))
def mem():
    s=[d.memory_stats() or {} for d in jax.local_devices()]
    return dict(in_use_gib=round(max(x.get('bytes_in_use',0) for x in s)/2**30,2),peak_gib=round(max(x.get('peak_bytes_in_use',0) for x in s)/2**30,2))
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
mcfg=getattr(model_lib.ModelConfig,'qwen3vl_8b')();mcfg.decoder_attention_backend=CONFIG.decoder_attention_backend
G=CONFIG.num_generations
order=json.loads(Path('/home/rebecca/geo3k-8b-v5p64-20261009/train-order-240.json').read_text());ds=data._load_hf_dataset(CONFIG.dataset_id,'train')
prompts=[];images=[]
for local in range(48):
    row=data.PrepareGeo3K().map(dict(ds[order[rank*48+local]]))
    p=data.apply_chat_template(processor,row['question'],CONFIG.system_prompt);prompts+=[p]*G;images+=[row['image']]*G
mesh=runtime.make_local_rollout_mesh(True)
rcfg=dataclasses.replace(mcfg,remat_config=model_lib.RematConfig.NONE)
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,rcfg,mesh=mesh,dtype=jnp.bfloat16)
rollout=qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(model=model,processor=processor,cache_config_or_size=CONFIG.rollout_cache_size,
    forced_vision_length=CONFIG.forced_vision_length,forced_vision_windows=CONFIG.forced_vision_windows,forced_vision_hw=CONFIG.forced_vision_hw)
cfg=base_rollout.RolloutConfig(max_tokens_to_generate=CONFIG.max_new_tokens,max_prompt_length=CONFIG.rollout_prompt_len,temperature=CONFIG.temperature,
    top_p=CONFIG.top_p,top_k=CONFIG.top_k,eos_tokens=runtime.qwen_stop_token_ids(processor),return_logprobs=True)
log(event='loaded',mem=mem(),rows=len(prompts),eos=list(cfg.eos_tokens))
splits=len(prompts)//CONFIG.rollout_batch_size
RUN_ID=[100]
def run(name,seed,continuous):
    RUN_ID[0]+=1
    c=copy.copy(cfg);c.seed=seed;gc.collect();t=time.time()
    out=runtime.generate_in_chunks(rollout,prompts,images,c,splits,RUN_ID[0],host_config=CONFIG,continuous=continuous)
    sec=time.time()-t;lens=np.array([len(x) for x in out.tokens]);term=np.array(out.terminated)
    log(event='run',name=name,seed=seed,continuous=continuous,sec=round(sec,2),mean_len=round(float(lens.mean()),1),
        truncated=int((~term).sum()),max_len=int(lens.max()),mem=mem())
    return out,sec
def compare(a,b):
    same=0;first=[];dl=[];dl_common=[]
    for ta,tb,la,lb in zip(a.tokens,b.tokens,a.logprobs,b.logprobs):
        ta=np.asarray(ta);tb=np.asarray(tb);n=min(len(ta),len(tb))
        eq=ta[:n]==tb[:n];div=int(np.argmin(eq)) if not eq.all() else n
        if len(ta)==len(tb) and eq.all():same+=1
        else:first.append(div)
        d=np.abs(np.asarray(la[:div])-np.asarray(lb[:div]));dl_common.append(d)
    d=np.concatenate(dl_common) if dl_common else np.zeros(1)
    return dict(rows=len(a.tokens),identical=same,first_div_median=float(np.median(first)) if first else None,
        first_div_min=int(min(first)) if first else None,dlogp_shared_prefix_mean=float(d.mean()),dlogp_p99=float(np.percentile(d,99)),
        dlogp_max=float(d.max()),prompt_tokens_equal=bool(np.array_equal(a.left_padded_prompt_tokens,b.left_padded_prompt_tokens)))
results={}
try:
    ga,tga=run('grouped',1,False)
    ca,tca=run('continuous',1,True)
    cmp=compare(ga,ca);log(event='compare',**cmp)
    def stats(o):
        lens=np.array([len(x) for x in o.tokens]);term=np.array(o.terminated)
        return dict(mean_len=float(lens.mean()),truncated_frac=float((~term).mean()),
                    mean_logp=float(np.mean(np.concatenate([np.asarray(x) for x in o.logprobs if len(x)]))))
    log(event='distribution',grouped=stats(ga),continuous=stats(ca))
    json.dump(dict(grouped=[[int(t) for t in x] for x in ga.tokens],continuous=[[int(t) for t in x] for x in ca.tokens]),
              open(R/f'analysis/cb-check/tokens-rank{rank}.json','w'))
    del ga,ca;gc.collect()
    gb,tgb=run('grouped',2,False);del gb;gc.collect()
    cb,tcb=run('continuous',2,True);del cb;gc.collect()
    log(event='timing',grouped_cold=round(tga,2),continuous_cold=round(tca,2),grouped_warm=round(tgb,2),continuous_warm=round(tcb,2),
        warm_gain_pct=round(100*(tcb/tgb-1),1))
except Exception as exc:
    import traceback;traceback.print_exc()
    log(event='failed',error=f'{type(exc).__name__}: {exc}'[:1500],mem=mem())
log(event='done')
