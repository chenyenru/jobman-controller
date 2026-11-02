import ml_dtypes  # Register the runtime bfloat16 dtype with NumPy.
import sys,json,os
from pathlib import Path
from types import SimpleNamespace
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p));import resolve_smoke_config_r3 as m
r=json.loads((p/'recipe.json').read_text());os.environ['COT_RUN_ID']='a'*32
args=m.argv_from_script((p/'smoke_v6e16.sh').read_text(),0);d={}
for arg in args[2:]:
 if '=' not in arg:continue
 k,v=arg.split('=',1)
 try:d[k]=json.loads(v)
 except Exception:d[k]=v
d['checkpoint_dir']='gs://rebecca_central1/afterpretraining/sft-gsm8k/gemma4-cot6144-central-v6e16/test'
c=SimpleNamespace(**d);m.check(c,r);c.max_seq_token_per_tpu=None;m.check(c,r)
c.max_seq_token_per_tpu=8192
try:m.check(c,r)
except ValueError as e:assert 'Dynamic microbatching' in str(e)
else:raise AssertionError('Dynamic configuration accepted')
print('PASS: absent/None accepted; active dynamic microbatching rejected; same batch/schedule')
