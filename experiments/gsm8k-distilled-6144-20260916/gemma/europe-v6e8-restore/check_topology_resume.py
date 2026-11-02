import os
os.environ['JAX_PLATFORMS']='cpu'
import json,hashlib,itertools,time
from pathlib import Path
import datasets
from datasets.distributed import split_dataset_by_node
import jax,jax.numpy as jnp,numpy as np,optax
from resume_guard import validate_resume,SOURCE_RECIPE
R=Path(__file__).parent;S=R.parent
rows=datasets.load_dataset('json',data_files=str(S/'data/train.jsonl'),split='train',streaming=True).shuffle(seed=42,buffer_size=7456)
assert rows.n_shards==1
first=list(itertools.islice(rows,64));key=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
source=[list(itertools.islice(split_dataset_by_node(rows,rank=r,world_size=4),16)) for r in range(4)]
assert sorted(key(v) for rank in source for v in rank[:8])==sorted(map(key,first[:32]))
assert sorted(key(v) for rank in source for v in rank[8:16])==sorted(map(key,first[32:64]))
meta=json.load(open('/home/rebecca/gemma4-step1-hf-transfer-20260918/checkpoint-manifest.json'))['native_metadata']
assert validate_resume(1,meta,recipe_hash='target',data_hash=meta['data_hash'])==4
base=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(optax.cosine_decay_schedule(1e-5,233,alpha=.1),b1=.9,b2=.95,eps=1e-8,weight_decay=.1))
a=optax.MultiSteps(base,2,use_grad_mean=True);b=optax.MultiSteps(base,4,use_grad_mean=True)
p=jnp.array([.25,-.5]);state=a.init(p)
for g in [jnp.array([2.,3.]),jnp.array([4.,5.])]:
 u,state=a.update(g,state,p);p=optax.apply_updates(p,u)
assert int(state.mini_step)==0 and int(state.gradient_step)==1
# Restore identical state into the new accumulation schedule. Compare next update.
q=p;target=state;ref=state
for g in [jnp.array([1.,2.]),jnp.array([3.,4.])]:
 u,ref=a.update(g,ref,p);p=optax.apply_updates(p,u)
for g in [jnp.array([0.,1.]),jnp.array([2.,3.]),jnp.array([2.,3.]),jnp.array([4.,5.])]:
 u,target=b.update(g,target,q);q=optax.apply_updates(q,u)
np.testing.assert_allclose(p,q,rtol=1e-6,atol=1e-8)
for x,y in zip(jax.tree.leaves(ref),jax.tree.leaves(target)):np.testing.assert_allclose(x,y,rtol=1e-6,atol=1e-8)
result=dict(at=time.time(),state='CPU_TOPOLOGY_RESUME_PASSED',data_hash=meta['data_hash'],source_consumed_examples=32,target_skipped_microbatches=4,next_global_batch_matches=True,optimizer_moments_and_schedule_preserved=True,tpu_restore_validated=False)
(R/'topology-resume-validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
