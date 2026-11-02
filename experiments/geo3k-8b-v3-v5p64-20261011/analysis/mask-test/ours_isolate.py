"""Our JAX model (CPU fp32): text-only logits (index mask), M-RoPE positions and vision embeddings for example 0."""
import dataclasses,json,os,sys
from pathlib import Path
os.environ.setdefault('JAX_PLATFORMS','cpu')
import numpy as np,jax,jax.numpy as jnp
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
def index_mask(text_positions,padding_mask=None):
    L=text_positions.shape[1];m=jnp.broadcast_to(jnp.tril(jnp.ones((L,L),bool))[None],(text_positions.shape[0],L,L))
    return m if padding_mask is None else m & padding_mask[:,None,:].astype(jnp.bool_)
model_lib.make_causal_mask_from_positions=index_mask
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,mcfg,mesh=None,dtype=jnp.float32)
text_prompt=processor.apply_chat_template([{'role':'system','content':CONFIG.system_prompt},{'role':'user','content':'In triangle ABC, angle A is 50 degrees and angle B is 60 degrees. Find angle C. Put the final answer inside \\boxed{}.'}],tokenize=False,add_generation_prompt=True)
(OUT/'text-prompt.txt').write_text(text_prompt)
enc=encode_batch(processor,[text_prompt],[[]],vcfg=mcfg.vision_config,max_length=4096,padding=False,truncation=False)
L=int(np.asarray(enc.input_mask)[0].sum())
logits,_=model(jnp.asarray(enc.input_tokens),jnp.asarray(enc.positions),None,None,None,jnp.asarray(enc.input_mask))
p=(OUT/'prompt-0.txt').read_text();img=Image.open(OUT/'image-0.png').convert('RGB')
enc2=encode_batch(processor,[p],[[img]],vcfg=mcfg.vision_config,max_length=4096,padding=False,truncation=False)
L2=int(np.asarray(enc2.input_mask)[0].sum())
emb=model.encode_vision(jnp.asarray(enc2.pixel_values,jnp.float32),enc2.vision_grid)
np.savez(OUT/'ours-isolate.npz',text_ids=np.asarray(enc.input_tokens)[0,:L],text_logits=np.asarray(logits[0,:L],np.float32),
         positions=np.asarray(enc2.positions)[:,0,:L2],vision_tokens=np.asarray(emb.tokens,np.float32),
         **{f'deepstack_{j}':np.asarray(d,np.float32) for j,d in enumerate(emb.deepstack)})
print('OURS_ISOLATE_DONE',np.asarray(emb.tokens).shape,[np.asarray(d).shape for d in emb.deepstack],flush=True)
