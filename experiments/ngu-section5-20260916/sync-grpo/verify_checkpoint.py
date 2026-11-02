import sys
from common import *
import numpy as np
import jax,jax.numpy as jnp,optax,orbax.checkpoint as ocp
from flax import nnx,linen as nn
from maxtext.configs import pyconfig, types
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.utils import model_creation_utils
from objective import loss
step=int(sys.argv[1])+1;p=config();work=R/f'step-{step:05d}'

checkpoint=str(BASE/'checkpoint/0/items') if step==0 else str(R/f'step-{step-1:05d}'/'weights')
args=['',str(Path(MAXTEXT_CONFIGS_DIR)/'base.yml')]+[f'{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in p['trainer'].items()]+['load_parameters_path='+checkpoint]
phase('CHECKPOINT_RESTORE_VERIFY',optimizer_step=step)
cfg=pyconfig.initialize(args,config_class=types.RLConfig)
save(work/'resolved-trainer.json',cfg.model_dump() if hasattr(cfg,'model_dump') else vars(cfg))
model,mesh=model_creation_utils.from_pretrained(cfg,wrap_with_tunix_adapter=False)
assert len(jax.devices())==8
model.eval()
graph,params,rest=nnx.split(model,nnx.Param,...)
# FP32 accumulation and Adam moments, model weights remain BF16.
params=jax.tree.map(lambda a:a.astype(jnp.float32),params)
tx=optax.adamw(1e-6,b1=.9,b2=.999,eps=1e-8,weight_decay=0.,mu_dtype=jnp.float32)
with jax.set_mesh(mesh),nn.logical_axis_rules(cfg.logical_axis_rules):
 pshard=jax.tree.map(lambda a:a.sharding,params)
 from jax.sharding import NamedSharding,PartitionSpec as P
 abstract_opt=jax.eval_shape(tx.init,params)
 def opt_layout(state):
  if isinstance(state,optax.ScaleByAdamState):return optax.ScaleByAdamState(count=NamedSharding(mesh,P()),mu=pshard,nu=pshard)
  return jax.tree.map(lambda a:NamedSharding(mesh,P()),state)
 oshard=tuple(opt_layout(x) for x in abstract_opt)
 phase('OPTIMIZER_INIT',optimizer_step=step,parameter_bytes=sum(a.size*a.dtype.itemsize for a in jax.tree.leaves(params)),first_shardings=[str(a.sharding) for a in jax.tree.leaves(params)[:3]],device_memory=[d.memory_stats() for d in jax.local_devices()])
 opt=jax.jit(tx.init,out_shardings=oshard)(params)
 if step:
  full=ocp.StandardCheckpointer().restore(str(R/f'step-{step-1:05d}'/'training'),target={'params':params,'optimizer':opt})
  params,opt=full['params'],full['optimizer']

  assert int(opt[0].count)==step
  assert all(bool(jnp.all(jnp.isfinite(a))) for a in jax.tree.leaves(full))
  before=nnx.state(model,nnx.Param)
  restored=jax.tree.map(lambda x:x.astype(jnp.bfloat16),params)
  assert jax.tree.structure(before)==jax.tree.structure(restored)
  assert all(bool(jnp.array_equal(a,b)) for a,b in zip(jax.tree.leaves(before),jax.tree.leaves(restored)))
  assert float(optax.global_norm(opt[0].mu))>0
  save(R/'checkpoint-restore-verified.json',dict(optimizer_step=step,adam_count=int(opt[0].count),all_finite=True,master_to_inference_weights_equal=True,protocol_hash=p['protocol_hash']))
phase('CHECKPOINT_RESTORE_VERIFIED',optimizer_step=step)
