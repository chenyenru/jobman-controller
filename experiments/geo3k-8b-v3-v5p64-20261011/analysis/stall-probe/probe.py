"""Periodic-stall probe without the model: (A) global all-reduce loop over all 32 chips, (B) local matmul on each
host's own chips (no cross-host collective). ~60 s each; per-iteration latency with wall-clock timestamps."""
import json,os,time
import numpy as np,jax,jax.numpy as jnp
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
jax.distributed.initialize()
rank=jax.process_index()
def log(**kw):print('PROBE '+json.dumps(dict(rank=rank,**kw)),flush=True)
mesh=Mesh(np.array(jax.devices()).reshape(8,4),('fsdp','tp'))
x=jax.make_array_from_callback((32*2048,8192),NamedSharding(mesh,P(('fsdp','tp'),None)),lambda idx:np.ones((2048,8192),np.float32)[: (idx[0].stop-idx[0].start)])
@jax.jit
def allred(a):return jax.lax.with_sharding_constraint(jnp.sum(a,axis=0,keepdims=True)*0+a*1.0001,NamedSharding(mesh,P(('fsdp','tp'),None)))
def run(name,f,arg,secs):
    jax.block_until_ready(f(arg))
    t_end=time.time()+secs;lat=[]
    while time.time()<t_end:
        t=time.time();arg=f(arg);jax.block_until_ready(arg);lat.append((round(t,3),round(time.time()-t,4)))
    v=np.array([l[1] for l in lat]);med=float(np.median(v))
    spikes=[l for l in lat if l[1]>max(5*med,med+0.05)]
    log(phase=name,n=len(lat),median_s=round(med,4),p99_s=round(float(np.percentile(v,99)),4),max_s=round(float(v.max()),3),n_spikes=len(spikes),spikes=spikes[:60])
    return arg
x=run('global-allreduce',allred,x,int(os.environ.get('PROBE_SECS','60')))
d=jax.local_devices()[0]
y=jax.device_put(jnp.ones((8192,8192),jnp.bfloat16),d)
@jax.jit
def mm(a):return (a@a*1e-4).astype(jnp.bfloat16)
run('local-matmul',mm,y,int(os.environ.get('PROBE_SECS','60')))
log(phase='done')
