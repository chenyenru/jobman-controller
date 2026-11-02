"""Compare two complete BF16 accumulation/update cycles against pinned Tunix."""
import json,types,sys
import jax,jax.numpy as jnp,numpy as np,optax
from flax import nnx
from tunix.sft import peft_trainer,utils
import gemma_split_train_step as split
distributed=len(sys.argv)>1
if distributed:jax.distributed.initialize(coordinator_address=sys.argv[2],num_processes=2,process_id=int(sys.argv[1]))
mesh=jax.sharding.Mesh(np.asarray(jax.devices()),('x',))
def global_state(obj):
    def place(a):
        raw=np.asarray(a);sh=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec('x') if raw.ndim else jax.sharding.PartitionSpec())
        return jax.make_array_from_callback(raw.shape,sh,lambda index:raw[index])
    nnx.update(obj,jax.tree.map(place,nnx.state(obj)))
class Config:
    max_seq_token_per_tpu=None
    def get_with_default(self,key,default):return 32 if key=='gradient_accumulation_steps' else default
class Model(nnx.Module):
    def __init__(self):self.w=nnx.Param(jnp.array([.25,-.5,.75,-1.],dtype=jnp.bfloat16))
def make(weighted):
    t=types.SimpleNamespace(model=Model(),config=Config(),_lora_enabled=False,_has_aux=False,_jitted_train_step_fn=None,_jitted_eval_step_fn=None)
    t.optimizer=nnx.Optimizer(t.model,optax.chain(optax.clip_by_global_norm(1.),optax.adam(.01,mu_dtype=jnp.bfloat16)),wrt=nnx.Param)
    t.grad_accumulator=peft_trainer.GradientAccumulator(t.model,nnx.Param,accumulator_dtype=jnp.bfloat16)
    t.gen_model_input_fn=lambda x:x
    def loss(model,x,target,mask):
        values=(model.w[...]*x-target).astype(jnp.float32)**2*mask
        if weighted:return utils.LossOutput(utils.WeightedMetric(jnp.sum(values),jnp.sum(mask)),{})
        return jnp.mean(values)
    t.loss_fn=loss;t._shard_optimizer=lambda mesh:None
    t.create_train_step_fn=lambda:types.MethodType(peft_trainer.PeftTrainer._train_step,t)
    t.create_eval_step_fn=lambda:lambda model,inputs:loss(model,**inputs)
    if distributed:
        for obj in [t.model,t.optimizer,t.grad_accumulator]:global_state(obj)
    return t
results=[]
for weighted in [False,True]:
    baseline=make(weighted);candidate=make(weighted)
    native=nnx.jit(baseline.create_train_step_fn(),donate_argnames=('optimizer','grad_accumulator'))
    separate,_=split.train_and_eval(candidate)
    largest=0.
    for i in range(64):
        inputs={'x':jnp.array([1.,2.,-1.,.5],jnp.bfloat16),'target':jnp.full((4,),((i%7)-3)*.125,jnp.bfloat16),'mask':jnp.array([1.,float(i%2),1.,float(i%3!=0)])}
        update=jnp.array((i+1)%32==0)
        a=native(baseline.model,baseline.optimizer,baseline.grad_accumulator,inputs,update)
        b=separate(inputs,update)
        for left,right in zip(jax.tree.leaves((a,nnx.state(baseline.model),nnx.state(baseline.optimizer),nnx.state(baseline.grad_accumulator))),jax.tree.leaves((b,nnx.state(candidate.model),nnx.state(candidate.optimizer),nnx.state(candidate.grad_accumulator))),strict=True):
            assert left.sharding==right.sharding,(left.sharding,right.sharding)
            for ls,rs in zip(left.addressable_shards,right.addressable_shards,strict=True):
                assert str(ls.index)==str(rs.index)
                aa=np.asarray(ls.data).astype(float);bb=np.asarray(rs.data).astype(float)
                largest=max(largest,float(np.max(np.abs(aa-bb))))
                np.testing.assert_allclose(aa,bb,rtol=0,atol=0)
        assert int(candidate.optimizer.step[...])==(i+1)//32
    results.append({'weighted':weighted,'microbatches':64,'optimizer_updates':2,'max_absolute_difference':largest})
print(json.dumps({'rank':jax.process_index(),'global_devices':jax.device_count(),'native_equivalence':results,'precision':'BF16 parameters and accumulator; native optimizer dtypes','tpu_memory_fit_verified':False}))

if distributed:jax.distributed.shutdown()
