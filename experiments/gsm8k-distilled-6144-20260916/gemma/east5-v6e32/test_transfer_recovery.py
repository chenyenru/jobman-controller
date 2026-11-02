import json,hashlib,os,tempfile
from pathlib import Path
import hf_restore as h
import resolve_restore_step2_split as r
C=Path(__file__).parent
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'receipt.json';good={'hf_revision':'a'*40,'checkpoint_step':2,'region':'us-east5','hf_repo':h.REPO,'all_sha256_and_crc32c_verified':True,'checkpoint_dir':'gs://rebecca_east5/'+h.PREFIX+'a'*40+'/native_checkpoint'}
 p.write_text(json.dumps(good));assert h.checkpoint_dir(p)==good['checkpoint_dir']
 for key,value in [('checkpoint_step',1),('region','us-central1'),('all_sha256_and_crc32c_verified',False),('hf_revision','main'),('checkpoint_dir','gs://rebecca_central1/else')]:
  p.write_text(json.dumps(dict(good,**{key:value})))
  try:h.checkpoint_dir(p)
  except ValueError:pass
  else:raise AssertionError(key)
os.environ['COT_RUN_ID']='0'*32
args=r.argv_from_script((C/'restore_step2_split.sh').read_text(),2);kv=dict(x.split('=',1) for x in args if '=' in x)
assert kv['allow_split_physical_axes']=='true' and kv['ici_fsdp_parallelism']=='16' and kv['ici_tensor_parallelism']=='2'
assert float(kv['per_device_batch_size'])*32*int(kv['gradient_accumulation_steps'])==32
assert 'rebecca_central1' not in ' '.join(args)
a=json.loads((C/'recipe.json').read_text());l=json.loads((C/'recovery-lineage.json').read_text())
assert hashlib.sha256((C/'recipe.json').read_bytes()).hexdigest()==l['target_recipe_sha256']
assert a['global_batch_size']==32 and a['gradient_accumulation_steps']==2
print('PASS step2-only pinned east5 import, negative locality/completeness checks, exact32-device mesh and global batch32; local only')
