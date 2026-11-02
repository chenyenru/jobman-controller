"""Time Qwen3-VL-8B vision patch-merger GELU: exact (erf, as HF/ours) vs tanh approximation (MaxText default).

Runs on every host (multi-host TPU needs all processes to initialize); each host times local device 0.
Shapes: merged tokens N (64 images x 256 merged tokens = 16384 per rollout chunk; 4096 = one chip's share),
merger dims 4608 -> 4608 -> 4096 (8B), bf16 params/activations like the vision tower.
"""
import json,time,sys
import jax,jax.numpy as jnp,numpy as np
jax.distributed.initialize()
dev=jax.local_devices()[0]
D,F,O=4608,4608,4096
def ln(x,g,b):
    x32=x.astype(jnp.float32);m=x32.mean(-1,keepdims=True);v=((x32-m)**2).mean(-1,keepdims=True)
    return (((x32-m)*jax.lax.rsqrt(v+1e-6))*g+b).astype(x.dtype)
def merger(p,x,approx):
    h=ln(x,p['g'],p['b'])@p['w1']+p['b1']
    h=jax.nn.gelu(h,approximate=approx)
    return h@p['w2']+p['b2']
k=jax.random.split(jax.random.key(0),4)
p=jax.device_put(dict(g=jnp.ones(D,jnp.float32),b=jnp.zeros(D,jnp.float32),
  w1=(jax.random.normal(k[0],(D,F))*D**-0.5).astype(jnp.bfloat16),b1=jnp.zeros(F,jnp.bfloat16),
  w2=(jax.random.normal(k[1],(F,O))*F**-0.5).astype(jnp.bfloat16),b2=jnp.zeros(O,jnp.bfloat16)),dev)
def timeit(f,*a,n=50):
    r=f(*a);jax.block_until_ready(r)
    for _ in range(3):jax.block_until_ready(f(*a))
    ts=[]
    for _ in range(n):
        t=time.perf_counter();jax.block_until_ready(f(*a));ts.append(time.perf_counter()-t)
    return float(np.median(ts))*1e3
res=[]
for N in (4096,16384):
    x=jax.device_put(jax.random.normal(k[2],(N,D)).astype(jnp.bfloat16),dev)
    row=dict(N=N)
    for approx in (False,True):
        tag='tanh' if approx else 'exact'
        g=jax.jit(lambda h,a=approx:jax.nn.gelu(h,approximate=a))
        h=jax.device_put(jax.random.normal(k[3],(N,F)).astype(jnp.bfloat16),dev)
        row[f'gelu_only_{tag}_ms']=timeit(g,h)
        fwd=jax.jit(lambda p,x,a=approx:merger(p,x,a))
        row[f'merger_fwd_{tag}_ms']=timeit(fwd,p,x)
        fb=jax.jit(jax.grad(lambda p,x,a=approx:merger(p,x,a).astype(jnp.float32).sum(),argnums=(0,1)))
        row[f'merger_fwd_bwd_{tag}_ms']=timeit(fb,p,x)
    fe=jax.jit(lambda p,x:merger(p,x,False));ft=jax.jit(lambda p,x:merger(p,x,True))
    a,b=np.asarray(fe(p,x),np.float32),np.asarray(ft(p,x),np.float32)
    row['out_max_abs_diff']=float(np.abs(a-b).max());row['out_rel_rms_diff']=float(np.sqrt(((a-b)**2).mean()/(a**2).mean()))
    res.append(row)
print('GELU_BENCH '+json.dumps(dict(process=jax.process_index(),device=str(dev),results=res)),flush=True)
print('GELU_BENCH_DONE',flush=True)
