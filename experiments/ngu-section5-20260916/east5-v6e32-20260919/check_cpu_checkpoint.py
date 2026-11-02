from ops import *
code='''import tempfile,numpy as np,jax,orbax.checkpoint as o
from pathlib import Path
options=o.options.MultiprocessingOptions(primary_host=None,active_processes={0},barrier_sync_key_prefix='local-test')
with tempfile.TemporaryDirectory() as tmp:
 path=str(Path(tmp)/'state');data={'params':{'w':np.arange(12,dtype=np.float32).reshape(3,4)},'optimizer':{'count':np.array(32,dtype=np.int32),'mu':np.ones((3,4),np.float32)}}
 with o.StandardCheckpointer(multiprocessing_options=options,use_ocdbt=False) as c:c.save(path,data);c.wait_until_finished()
 target=jax.tree.map(jax.numpy.asarray,data)
 with o.StandardCheckpointer() as c:actual=c.restore(path,target=target)
 for a,b in zip(jax.tree.leaves(data),jax.tree.leaves(actual)):np.testing.assert_array_equal(a,np.asarray(b))
 print('PASS: process-local NumPy checkpoint restores into JAX target with optimizer state intact')
'''
print(ssh('JAX_PLATFORMS=cpu /home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python -',input=code,timeout=120))
