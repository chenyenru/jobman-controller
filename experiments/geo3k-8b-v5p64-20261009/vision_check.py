"""TPU check: vision embeddings with windowed vs full-sequence Splash attention on real Geo3K images.

Runs on all eight hosts (JAX distributed init); each host encodes 16 of its own training images with the
rollout layout (fsdp4) through both paths and reports relative differences. No GCS writes.
"""
import dataclasses,json,os,sys,time
from pathlib import Path
R=Path('/home/rebecca/geo3k-8b-v5p64-20261009')
import jax,jax.numpy as jnp,numpy as np
from qwen3vl.grpo import data,runtime
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib,params as params_lib,vision as vision_lib
from qwen3vl.utils import load_processor,encode_batch

CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false','--set','runtime.run_id=qwen3vl-8b-geo3k-vcheck'])
runtime.initialize_jax(rollout_engine='vanilla')
rank=jax.process_index()
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
mcfg=getattr(model_lib.ModelConfig,'qwen3vl_8b')();mcfg.decoder_attention_backend=CONFIG.decoder_attention_backend
rcfg=dataclasses.replace(mcfg,remat_config=model_lib.RematConfig.NONE)
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,rcfg,mesh=runtime.make_local_rollout_mesh(True),dtype=jnp.bfloat16)
order=json.loads((R/'train-order-240.json').read_text());ds=data._load_hf_dataset(CONFIG.dataset_id,'train')
rows=[data.PrepareGeo3K().map(dict(ds[order[(i//16)*128+rank*16+i%16]])) for i in range(16)]
prompts=[data.apply_chat_template(processor,r['question'],CONFIG.system_prompt) for r in rows]
enc=encode_batch(processor,prompts,[[r["image"]] for r in rows],vcfg=mcfg.vision_config,max_length=CONFIG.rollout_prompt_len,padding=True)
pix=jnp.asarray(enc.pixel_values,dtype=jnp.bfloat16)

def run(window,pixels=None,grid=None):
    vision_lib.VISION_WINDOW_MAX=window;jax.clear_caches()
    t=time.time();emb=model.encode_vision(pix if pixels is None else pixels,enc.vision_grid if grid is None else grid)
    tok=np.asarray(jax.device_get(emb.tokens),dtype=np.float32)
    ds_=[np.asarray(jax.device_get(f),dtype=np.float32) for f in emb.deepstack]
    return tok,ds_,time.time()-t
n=int(pix.shape[0]);target=((n+1023)//1024+1)*1024
grid=enc.vision_grid;hw=int(np.asarray(grid.pos_embed_idx).shape[1]);wins=int(np.asarray(grid.cu_seqlens).shape[0])-1
ppix,pgrid=vision_lib.pad_vision_inputs(pix,grid,target_patches=target,target_windows=wins+1,target_hw=hw+(target-n))
full,full_ds,_=run(0)
padded,padded_ds,_=run(0,ppix,pgrid)
win,win_ds,_=run(1024)
m=full.shape[0];padded=padded[:m];padded_ds=[x[:m] for x in padded_ds]
rel=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
cosmin=lambda a,b:float(np.min(np.sum(a*b,-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-12)))
res=dict(rank=rank,patches=n,padded_to=target,
  full_vs_padded=dict(rel_tokens=rel(padded,full),cos_min=cosmin(padded,full),rel_deepstack=[rel(a,b) for a,b in zip(padded_ds,full_ds)]),
  windowed_vs_full=dict(rel_tokens=rel(win,full),cos_min=cosmin(win,full),rel_deepstack=[rel(a,b) for a,b in zip(win_ds,full_ds)]),
  windowed_vs_padded=dict(rel_tokens=rel(win,padded),cos_min=cosmin(win,padded)))
print('VISION_CHECK2 '+json.dumps(res),flush=True)
