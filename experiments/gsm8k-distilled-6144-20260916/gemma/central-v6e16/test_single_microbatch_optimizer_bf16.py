import ast
from pathlib import Path
import jax,jax.numpy as jnp,numpy as np,optax
s=Path(__file__).with_name('run_train.py').read_text();f=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='accumulated_optimizer')
env=dict(optax=optax,ACCUMULATION_STEPS=1,CFG={'gradient_clipping_threshold':1.0},original_get_optimizer=lambda *a:optax.adamw(1e-5,b1=.9,b2=.95,eps=1e-8,weight_decay=.1,mu_dtype=jnp.bfloat16))
exec(compile(ast.Module(body=[f],type_ignores=[]),'optimizer','exec'),env)
new=env['accumulated_optimizer'](None,None);old=optax.MultiSteps(optax.chain(optax.clip_by_global_norm(1.),optax.adamw(1e-5,b1=.9,b2=.95,eps=1e-8,weight_decay=.1,mu_dtype=jnp.bfloat16)),every_k_schedule=1,use_grad_mean=True)
p={'w':(jnp.arange(128,dtype=jnp.float32)/128).astype(jnp.bfloat16)};q=p;a=new.init(p);b=old.init(q)
size=lambda t:sum(x.size*x.dtype.itemsize for x in jax.tree.leaves(t))
assert size(a)<size(b)
for i in range(3):
 g={'w':jnp.sin(jnp.arange(128,dtype=jnp.float32)+i).astype(jnp.bfloat16)}
 u,a=new.update(g,a,p);v,b=old.update(g,b,q);p=optax.apply_updates(p,u);q=optax.apply_updates(q,v)
 np.testing.assert_array_equal(np.asarray(p['w'],dtype=np.float32),np.asarray(q['w'],dtype=np.float32))
print('PASS: same clipped AdamW updates across 3 steps; fewer optimizer state bytes',size(a),size(b))
