import sys
from common import *
import numpy as np
import jax,jax.numpy as jnp,optax,orbax.checkpoint as ocp
from flax import nnx,linen as nn
from maxtext.configs import pyconfig, types
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.utils import model_creation_utils
from objective import loss
step=0;p=config();work=R/f'step-{step:05d}'
batch=json.loads((work/'batch.json').read_text());assert batch['protocol_hash'] in p.get('accepted_rollout_protocol_hashes',[])+[p['protocol_hash']]
checkpoint=str(BASE/'checkpoint/0/items') if step==0 else str(R/f'step-{step-1:05d}'/'weights')
args=['',str(Path(MAXTEXT_CONFIGS_DIR)/'base.yml')]+[f'{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in p['trainer'].items()]+['load_parameters_path='+checkpoint]
phase('PREFILL_DIAGNOSTIC',optimizer_step=1)
cfg=pyconfig.initialize(args,config_class=types.RLConfig)
save(work/'resolved-trainer.json',cfg.model_dump() if hasattr(cfg,'model_dump') else vars(cfg))
model,mesh=model_creation_utils.from_pretrained(cfg,wrap_with_tunix_adapter=False)
assert len(jax.devices())==8
model.eval()
graph,params,rest=nnx.split(model,nnx.Param,...)
# FP32 accumulation and Adam moments, model weights remain BF16.
params=jax.tree.map(lambda a:a.astype(jnp.float32),params)

with jax.set_mesh(mesh),nn.logical_axis_rules(cfg.logical_axis_rules):
 def forward(ps,state,ids,pos,seg):
  m=nnx.merge(graph,jax.tree.map(lambda x:x.astype(jnp.bfloat16),ps),jax.tree.map(lambda x:x,state))
  return jax.nn.log_softmax(m(decoder_input_tokens=ids,decoder_positions=pos,decoder_segment_ids=seg).astype(jnp.float32))
 fn=jax.jit(forward);out=[]
 for g in batch['groups']:
  ids=np.zeros((1,2048),np.int32);seg=ids.copy();n=len(g['prompt']);ids[0,:n]=g['prompt'];seg[0,:n]=1
  z=fn(params,rest,jnp.array(ids),jnp.arange(2048)[None,:],jnp.array(seg))
  out.append(np.array(z[0,n-1]));del z
 np.savez_compressed(R/'base-first-token-logps.npz',logps=np.stack(out))
phase('PREFILL_DIAGNOSTIC_SAVED',optimizer_step=1)
