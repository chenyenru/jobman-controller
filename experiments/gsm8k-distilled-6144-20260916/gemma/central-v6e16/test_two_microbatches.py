import ast,json
from pathlib import Path
import jax,jax.numpy as jnp,numpy as np,optax
c=Path(__file__).resolve().parent;r=json.loads((c/'recipe.json').read_text());assert r['device_count']*r['per_device_batch_size']*r['gradient_accumulation_steps']==32
assert r['optimizer_updates']==233 and r['max_length']==6144 and r['global_batch_size']==32
f=next(n for n in ast.parse((c/'run_train.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='accumulated_optimizer')
base=lambda *args:optax.adamw(1e-5,b1=.9,b2=.95,eps=1e-8,weight_decay=.1)
e=dict(optax=optax,ACCUMULATION_STEPS=2,CFG=r,original_get_optimizer=base);exec(compile(ast.Module(body=[f],type_ignores=[]),'optimizer','exec'),e)
tx=e['accumulated_optimizer'](None,None);ref=optax.chain(optax.clip_by_global_norm(1.),base());p={'w':jnp.arange(128,dtype=jnp.float32)/128};q=p;s=tx.init(p);t=ref.init(q)
for i in range(3):
 g={'w':jnp.sin(jnp.arange(128)+i)};h={'w':jnp.cos(jnp.arange(128)+i)}
 u,s=tx.update(g,s,p);assert np.all(np.asarray(u['w'])==0)
 u,s=tx.update(h,s,p);v,t=ref.update(jax.tree.map(lambda a,b:(a+b)/2,g,h),t,q)
 p=optax.apply_updates(p,u);q=optax.apply_updates(q,v);np.testing.assert_allclose(p['w'],q['w'],rtol=1e-6,atol=1e-8)
print('PASS: update every two microbatches equals clipped mean-gradient AdamW; global batch32,233updates,6144tokens preserved')
