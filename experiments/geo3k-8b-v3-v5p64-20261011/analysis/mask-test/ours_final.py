"""Dev code (index mask default) with the vision tower forced to fp32 compute: full image prompts vs HF fp32."""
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
assert model_lib.CAUSAL_MASK_MODE=='index',model_lib.CAUSAL_MASK_MODE
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false'])
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
mcfg=model_lib.ModelConfig.qwen3vl_8b();mcfg.decoder_attention_backend='xla'
mcfg=dataclasses.replace(mcfg,param_dtype=jnp.float32,remat_config=model_lib.RematConfig.NONE)
model=params_lib.create_model_from_safe_tensors(CONFIG.model_id,mcfg,mesh=None,dtype=jnp.float32)
for path,m in nnx.iter_graph(model.visual):
    if hasattr(m,'dtype') and isinstance(m,nnx.Module):
        try:m.dtype=jnp.float32
        except Exception:pass
meta=json.loads((OUT/'meta.json').read_text())
def lsm(x):x=x-x.max(-1,keepdims=True);return x-np.log(np.exp(x).sum(-1,keepdims=True))
kls=[];tops=[];mx=0
for i in range(meta['n']):
    enc=encode_batch(processor,[(OUT/f'prompt-{i}.txt').read_text()],[[Image.open(OUT/f'image-{i}.png').convert('RGB')]],vcfg=mcfg.vision_config,max_length=4096,padding=False,truncation=False)
    L=int(np.asarray(enc.input_mask)[0].sum())
    logits,_=model(jnp.asarray(enc.input_tokens),jnp.asarray(enc.positions),jnp.asarray(enc.pixel_values,jnp.float32),enc.vision_grid,None,jnp.asarray(enc.input_mask))
    h=np.load(OUT/f'hfslow-{i}.npz');s=L-h['tail'].shape[0]
    o=np.asarray(logits[0,s:L],np.float32);H=h['tail'];a,b=lsm(H),lsm(o)
    kl=(np.exp(a)*(a-b)).sum(-1);kls.append(kl.mean());tops.append((o.argmax(-1)==H.argmax(-1)).mean());mx=max(mx,np.abs(o-H).max())
    print(f'example {i}: KL mean {kl.mean():.2e} max {kl.max():.2e} top-1 {tops[-1]*100:.1f}% max|dlogit| {np.abs(o-H).max():.4f}',flush=True)
print(f'ALL dev code (index mask, fp32 vision) vs HF fp32: mean KL {np.mean(kls):.2e} top-1 {np.mean(tops)*100:.1f}% max|dlogit| {mx:.4f}')
print('MASK_TEST_DONE',flush=True)
