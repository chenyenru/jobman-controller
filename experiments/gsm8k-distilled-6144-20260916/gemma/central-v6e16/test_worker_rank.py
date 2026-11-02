"""CPU regression for the actual trainer identity guard; not a TPU smoke."""
from pathlib import Path
import textwrap,types,sys,tempfile,time,json,numpy as np
s=Path(__file__).with_name('run_train.py').read_text()
block=s[s.index('  worker_index ='):s.index('  if EXPECTED_RESTORE:',s.index('  worker_index ='))]
class J:
 process_count=staticmethod(lambda:4)
 process_index=staticmethod(lambda:2)
m=types.ModuleType('jax.experimental');m.multihost_utils=types.SimpleNamespace(process_allgather=lambda x:np.array([2,1,0,3]));sys.modules['jax.experimental']=m
with tempfile.TemporaryDirectory() as d:
 env=dict(os=types.SimpleNamespace(environ={'COT_WORKER_INDEX':'0'}),run_id='test',jax=J,ROOT=Path(d),json=json,time=time)
 exec(textwrap.dedent(block),env)
 assert json.loads((Path(d)/'worker-rank-identity.json').read_text())['jax_process']==2
 for bad in ([0,0,2,3],[0,1,2],[0,1,2,4]):
  m.multihost_utils.process_allgather=lambda x:np.array(bad)
  try:exec(textwrap.dedent(block),env)
  except RuntimeError:pass
  else:raise AssertionError('Invalid worker map accepted')
print('PASS: rank permutation accepted; duplicate/missing/invalid worker rejected')
