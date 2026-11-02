"""Our vision tower layer by layer (CPU), with compute dtype bf16 (as built) and forced fp32."""
import dataclasses,json,os,sys
from pathlib import Path
os.environ.setdefault('JAX_PLATFORMS','cpu')
import numpy as np,jax,jax.numpy as jnp
from flax import nnx
from PIL import Image
R=Path(sys.argv[1]);OUT=Path(sys.argv[2])
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib,params as params_lib
from qwen3vl.utils import load_processor,encode_batch
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false'])
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
mcfg=model_lib.ModelConfig.qwen3vl_8b();mcfg.decoder_attention_backend='xla'
mcfg=dataclasses.replace(mcfg,param_dtype=jnp.float32,remat_config=model_lib.RematConfig.NONE)
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,mcfg,mesh=None,dtype=jnp.float32)
vis=model.visual
print('vision param dtypes',sorted({str(x.dtype) for x in jax.tree.leaves(nnx.state(vis,nnx.Param))}),'compute dtype',vis.dtype,flush=True)
p=(OUT/'prompt-0.txt').read_text();img=Image.open(OUT/'image-0.png').convert('RGB')
enc=encode_batch(processor,[p],[[img]],vcfg=mcfg.vision_config,max_length=4096,padding=False,truncation=False)
pix=jnp.asarray(enc.pixel_values,jnp.float32);pre=enc.vision_grid
def run(tag):
    out={}
    x=vis.patch_embed(pix);out['patch_embed']=x
    raw=vis.pos_embed.embedding[pre.pos_embed_idx];pe=(raw*pre.pos_embed_weights[...,None]).sum(axis=-3)
    pos=jnp.take_along_axis(pe,pre.pos_embed_gather[...,None],axis=-2);out['pos_embed']=pos
    x=x+pos.astype(x.dtype);out['after_pos']=x
    ds=0
    for i,blk in enumerate(vis.blocks):
        x=blk(x,pre.cos,pre.sin,pre.cu_seqlens);out[f'block_{i:02d}']=x
        if i in vis.deepstack_visual_indexes:out[f'deepstack_{ds}']=vis.deepstack_mergers[ds](x);ds+=1
    out['merger']=vis.merger(x)
    np.savez(OUT/f'ours-vision-{tag}.npz',**{k:np.asarray(v,np.float32) for k,v in out.items()},cos=np.asarray(pre.cos),sin=np.asarray(pre.sin))
    print('saved',tag,flush=True)
run('bf16compute')
for path,m in nnx.iter_graph(vis):
    if hasattr(m,'dtype') and isinstance(m,nnx.Module):
        try:m.dtype=jnp.float32
        except Exception:pass
print('forced compute dtype',vis.dtype,vis.blocks[0].attn.dtype,vis.blocks[0].attn.qkv_proj.dtype,vis.blocks[0].norm1.dtype,flush=True)
run('fp32compute')
print('OURS_VISION_DONE',flush=True)
