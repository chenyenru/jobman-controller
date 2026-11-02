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
worker=int(os.environ['GRPO_WORKER']); batch=api('/batch/'+str(worker)); state=api('/state');save(work/'batch.json',batch)
claim=json.loads((R/'claim.json').read_text());jax.distributed.initialize(coordinator_address=claim['coordinator']+':25000',num_processes=4,process_id=worker,initialization_timeout=300)
checkpoint=state['weights']
args=['',str(Path(MAXTEXT_CONFIGS_DIR)/'base.yml')]+[f'{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in p['trainer'].items()]+['load_parameters_path='+checkpoint]
phase('ACTOR_LOADING',optimizer_step=step)
cfg=pyconfig.initialize(args,config_class=types.RLConfig)
save(work/'resolved-trainer.json',cfg.model_dump() if hasattr(cfg,'model_dump') else vars(cfg))
model,mesh=model_creation_utils.from_pretrained(cfg,wrap_with_tunix_adapter=False)
assert len(jax.devices())==16 and jax.process_count()==4 and jax.local_device_count()==4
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
  full=ocp.StandardCheckpointer().restore(state['training'],target={'params':params,'optimizer':opt})
  params,opt=full['params'],full['optimizer']
  jax.block_until_ready(full)
 assert int(opt[0].count)==step

 def logits(ps,state,ids,positions,segments):
  m=nnx.merge(graph,jax.tree.map(lambda x:x.astype(jnp.bfloat16),ps),jax.tree.map(lambda x:x,state))
  return m(decoder_input_tokens=ids,decoder_positions=positions,decoder_segment_ids=segments)
 def tokenlogps(ps,state,ids,positions,segments,targets):
  z=logits(ps,state,ids,positions,segments).astype(jnp.float32)
  return jnp.take_along_axis(jax.nn.log_softmax(z),targets[...,None],axis=-1)[...,0]
 input_sharding=NamedSharding(mesh,P('data',None))
 score=jax.jit(tokenlogps,out_shardings=input_sharding)
 def objective(ps,state,ids,pos,seg,targets,old,beh,adv,mask,den):
  return loss(tokenlogps(ps,state,ids,pos,seg,targets),old,beh,adv,mask,den)
 grad=jax.jit(jax.value_and_grad(objective))
 denominator=batch['denominator']
 groups=[batch['group'],api('/batch/'+str(worker+4))['group']];assert all(len(g['completions'])==16 for g in groups)
 accumulated=None;total_loss=0.;max_difference=0.;first_max=0.;absolute_difference_sum=0.
 def distributed(x):return jax.make_array_from_process_local_data(input_sharding,x)
 for ci,(g,c) in enumerate((g,c) for g in groups for c in g['completions']):
   mean=sum(item['correct'] for item in g['completions'])/16
   tokens=g['prompt']+c['tokens'];n=len(tokens)-1;start=len(g['prompt'])-1
   ids=np.zeros((1,10240),np.int32);targets=ids.copy();segments=ids.copy();mask=np.zeros_like(ids,dtype=bool);beh=np.zeros_like(ids,dtype=np.float32)
   ids[0,:n]=tokens[:-1];targets[0,:n]=tokens[1:];segments[0,:n]=1;mask[0,start:n]=True;beh[0,start:n]=c['behavior_logps']
   pos=np.arange(10240,dtype=np.int32)[None,:]
   inputs=tuple(distributed(x) for x in [ids,pos,segments,targets])
   phase('ACTOR_SCORING',optimizer_step=step,microbatch=ci,worker=worker)
   old=score(params,rest,*inputs);jax.block_until_ready(old)
   local=np.asarray(jax.device_get(old.addressable_shards[0].data));assert local.shape==ids.shape
   observed=local[mask];assert np.all(np.isfinite(observed))
   diff=observed-beh[mask];max_difference=max(max_difference,float(np.max(np.abs(diff))));first_max=max(first_max,float(abs(diff[0])));absolute_difference_sum+=float(np.sum(abs(diff)))
   save(work/f'actor-logps-{ci:03d}.json',dict(logps=observed.tolist(),mean_difference=float(np.mean(diff)),mean_absolute_difference=float(np.mean(np.abs(diff))),max_difference=float(np.max(np.abs(diff)))))
   phase('BACKWARD',optimizer_step=step,microbatch=ci,worker=worker)
   value,grads=grad(params,rest,*inputs,old,distributed(beh),distributed(np.array([[float(c['correct'])-mean]],np.float32)),distributed(mask),denominator)
   jax.block_until_ready(grads);total_loss+=float(value)
   if accumulated is None:accumulated=jax.tree.map(lambda x:x.astype(jnp.float32),grads)
   else:accumulated=jax.tree.map(lambda a,b:a+b.astype(jnp.float32),accumulated,grads)
   del grads,old
 from jax.experimental import multihost_utils
 stats=np.asarray(multihost_utils.process_allgather(np.array([max_difference,first_max,absolute_difference_sum],np.float64))).reshape(4,3)
 max_difference=float(stats[:,0].max());first_max=float(stats[:,1].max());absolute_difference_sum=float(stats[:,2].sum())
 norm=float(optax.global_norm(accumulated));assert np.isfinite(norm) and norm>0
 assert first_max<p['validation_guards']['max_first_token_logprob_difference'] and absolute_difference_sum/denominator<p['validation_guards']['max_mean_absolute_logprob_difference'],'Sampler/learner probability consistency regression'
 assert np.isfinite(total_loss)
 phase('OPTIMIZER_UPDATE',optimizer_step=step,gradient_norm=norm)
 updates,opt=jax.jit(tx.update,out_shardings=(pshard,oshard))(accumulated,opt,params)
 new=jax.jit(optax.apply_updates,out_shardings=pshard)(params,updates)
 new=jax.tree.map(lambda a:a.astype(jnp.float32),new)
 jax.block_until_ready(new)
 delta=float(optax.global_norm(jax.tree.map(lambda a,b:a.astype(jnp.float32)-b.astype(jnp.float32),new,params)))
 assert np.isfinite(delta) and delta>0,'BF16 parameters did not change'
 pure=jax.tree.map(lambda v:{'value':v[...].astype(jnp.bfloat16)},new,is_leaf=lambda x:isinstance(x,nnx.Variable))
 record=dict(optimizer_step=step+1,gradient_norm=norm,parameter_delta_norm=delta,loss=total_loss,max_behavior_actor_logprob_difference=max_difference,first_token_max_difference=first_max,mean_absolute_logprob_difference=absolute_difference_sum/denominator,response_tokens=denominator,accepted_reward_mean=batch['accepted_reward_mean'],attempted_groups=batch['attempted_groups'],protocol_hash=p['protocol_hash'])
 save(work/'update-pending.json',record)
 phase('CHECKPOINT_SAVING',optimizer_step=step,computed_optimizer_step=step+1)
 with ocp.StandardCheckpointer() as checkpointer:
  checkpointer.save(state['next_checkpoint']+'/weights',pure);checkpointer.wait_until_finished()
  checkpointer.save(state['next_checkpoint']+'/training',{'params':new,'optimizer':opt});checkpointer.wait_until_finished()
 multihost_utils.sync_global_devices('checkpoint-complete-'+str(step+1))
 record['at']=time.time();save(work/'update.json',record)
 save(R/'worker-latest-update.json',dict(optimizer_step=step+1,at=record['at'],protocol_hash=p['protocol_hash']))
 phase('UPDATE_SAVED',optimizer_step=step+1)

jax.distributed.shutdown()
