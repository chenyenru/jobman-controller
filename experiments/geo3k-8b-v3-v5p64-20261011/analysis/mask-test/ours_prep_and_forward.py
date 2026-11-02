"""Our JAX model on CPU (fp32): encode N Geo3K test prompts with our pipeline, run the forward pass with
(a) the current M-RoPE-time-position causal mask and (b) a token-index causal mask; save tail logits.

usage: ours_prep_and_forward.py <experiment_root> <out_dir> <n_examples>
"""
import dataclasses,json,os,sys
from pathlib import Path
os.environ.setdefault('JAX_PLATFORMS','cpu')
import numpy as np,jax,jax.numpy as jnp
R=Path(sys.argv[1]);OUT=Path(sys.argv[2]);N=int(sys.argv[3]);OUT.mkdir(parents=True,exist_ok=True)
from qwen3vl.grpo import data
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib,params as params_lib
from qwen3vl.utils import load_processor,encode_batch
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false'])
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
mcfg=model_lib.ModelConfig.qwen3vl_8b();mcfg.decoder_attention_backend='xla'
mcfg=dataclasses.replace(mcfg,param_dtype=jnp.float32,remat_config=model_lib.RematConfig.NONE)
ds=data._load_hf_dataset(CONFIG.dataset_id,'test')
rows=[data.PrepareGeo3K().map(dict(ds[i])) for i in range(N)]
prompts=[data.apply_chat_template(processor,r['question'],CONFIG.system_prompt) for r in rows]
for i,(r,p) in enumerate(zip(rows,prompts)):
    r['image'].save(OUT/f'image-{i}.png');(OUT/f'prompt-{i}.txt').write_text(p)
(OUT/'meta.json').write_text(json.dumps(dict(n=N,max_image_pixels=CONFIG.max_image_pixels,model=str(CONFIG.model_id),labels=[r['label'] for r in rows])))
print('loading model fp32 on CPU',flush=True)
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,mcfg,mesh=None,dtype=jnp.float32)
orig_mask=model_lib.make_causal_mask_from_positions
def index_mask(text_positions,padding_mask=None):
    L=text_positions.shape[1];m=jnp.broadcast_to(jnp.tril(jnp.ones((L,L),bool))[None],(text_positions.shape[0],L,L))
    return m if padding_mask is None else m & padding_mask[:,None,:].astype(jnp.bool_)
IMAGE_PAD=mcfg.vision_config.image_pad_id
for i,(r,p) in enumerate(zip(rows,prompts)):
    enc=encode_batch(processor,[p],[[r['image']]],vcfg=mcfg.vision_config,max_length=4096,padding=False,truncation=False)
    toks=np.asarray(enc.input_tokens)[0];L=int(np.asarray(enc.input_mask)[0].sum())
    img=np.flatnonzero(toks[:L]==IMAGE_PAD);tail_start=int(img.max())+1
    out=dict(input_ids=toks[:L],tail_start=tail_start,n_image_tokens=len(img),positions=np.asarray(enc.positions)[:,0,:L])
    for name,maskfn in (('position_mask',orig_mask),('index_mask',index_mask)):
        model_lib.make_causal_mask_from_positions=maskfn
        logits,_=model(jnp.asarray(enc.input_tokens),jnp.asarray(enc.positions),jnp.asarray(enc.pixel_values,jnp.float32),enc.vision_grid,None,jnp.asarray(enc.input_mask))
        out[name]=np.asarray(logits[0,tail_start:L],np.float32)
        print(f'example {i} {name}: L={L} image tokens={len(img)} tail={L-tail_start}',flush=True)
    model_lib.make_causal_mask_from_positions=orig_mask
    np.savez(OUT/f'ours-{i}.npz',**out)
print('OURS_DONE',flush=True)
