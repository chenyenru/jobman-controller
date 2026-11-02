import sys
from common import *
import numpy as np
import jax,jax.numpy as jnp,optax,orbax.checkpoint as ocp
from flax import nnx,linen as nn
from maxtext.configs import pyconfig, types
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.utils import model_creation_utils
from objective import loss
step=int(sys.argv[1]);p=config();work=R/f'step-{step:05d}'
batch=json.loads((work/'batch.json').read_text());assert batch['protocol_hash'] in p.get('accepted_rollout_protocol_hashes',[])+[p['protocol_hash']]
checkpoint=str(BASE/'checkpoint/0/items') if step==0 else str(R/f'step-{step-1:05d}'/'weights')
args=['',str(Path(MAXTEXT_CONFIGS_DIR)/'base.yml')]+[f'{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in p['trainer'].items()]+['load_parameters_path='+checkpoint]
phase('UPDATED_ROLLOUT_VERIFY',optimizer_step=0)
cfg=pyconfig.initialize(args,config_class=types.RLConfig)
save(work/'resolved-trainer.json',cfg.model_dump() if hasattr(cfg,'model_dump') else vars(cfg))
model,mesh=model_creation_utils.from_pretrained(cfg,wrap_with_tunix_adapter=False)
assert len(jax.devices())==8
model.eval()
graph,params,rest=nnx.split(model,nnx.Param,...)
# FP32 accumulation and Adam moments, model weights remain BF16.
params=jax.tree.map(lambda a:a.astype(jnp.float32),params)

with jax.set_mesh(mesh),nn.logical_axis_rules(cfg.logical_axis_rules):
 def score(ps,state,ids,pos,seg,targets):
  m=nnx.merge(graph,jax.tree.map(lambda x:x.astype(jnp.bfloat16),ps),jax.tree.map(lambda x:x,state))
  z=m(decoder_input_tokens=ids,decoder_positions=pos,decoder_segment_ids=seg).astype(jnp.float32)
  return jnp.take_along_axis(jax.nn.log_softmax(z),targets[...,None],axis=-1)[...,0]
 fn=jax.jit(score);diffs=[];first=[]
 for gi,g in enumerate(batch['groups']):
  for ci,c in enumerate(g['completions']):
   ts=g['prompt']+c['tokens'];n=len(ts)-1;start=len(g['prompt'])-1
   ids=np.zeros((1,10240),np.int32);targets=ids.copy();seg=ids.copy()
   ids[0,:n]=ts[:-1];targets[0,:n]=ts[1:];seg[0,:n]=1
   phase('UPDATED_ROLLOUT_VERIFY',optimizer_step=0,microbatch=gi*16+ci)
   out=np.array(fn(params,rest,jnp.array(ids),jnp.arange(10240)[None,:],jnp.array(seg),jnp.array(targets)))[0,start:n]
   assert np.all(np.isfinite(out))
   d=out-np.array(c['behavior_logps']);diffs.extend(d.tolist());first.append(float(d[0]))
   save(work/f'actor-logps-{gi*16+ci:03d}.json',dict(logps=out.tolist(),max_difference=float(np.max(abs(d))),mean_absolute_difference=float(np.mean(abs(d)))))
 result=dict(completions=128,tokens=len(diffs),absolute_difference_quantiles=np.quantile(abs(np.array(diffs)),[.5,.9,.99,.999,1]).tolist(),mean_absolute_difference=float(np.mean(abs(np.array(diffs)))),first_token_max_difference=max(map(abs,first)),protocol_hash=p['protocol_hash'])
 save(R/'updated-rollout-verification.json',result)
phase('UPDATED_ROLLOUT_VERIFIED',optimizer_step=0)
