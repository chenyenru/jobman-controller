import json,sys,types,hashlib,runpy,tempfile
from pathlib import Path
c=Path(__file__).resolve().parent;m=runpy.run_path(str(c/'central_checkpoint.py'));r=json.loads((c/'step1-recovery-receipt.json').read_text());committed={k:v for k,v in r.items() if k not in ('manifest_uri','manifest_sha256','recorded_at','native_commit_timestamp_nsecs')};raw=json.dumps(committed,sort_keys=True).encode();assert hashlib.sha256(raw).hexdigest()==r['manifest_sha256']
class Bucket:
 location='US-CENTRAL1'
 def reload(self,**kw):pass
 def blob(self,name):
  assert name==r['manifest_uri'].split('gs://rebecca_central1/')[1]
  return types.SimpleNamespace(download_as_bytes=lambda **kw:raw)
storage=types.SimpleNamespace(Client=lambda:types.SimpleNamespace(bucket=lambda name:Bucket()))
google=types.ModuleType('google');cloud=types.ModuleType('google.cloud');cloud.storage=storage;google.cloud=cloud;sys.modules['google']=google;sys.modules['google.cloud']=cloud
for uri in (r['checkpoint_dir'],r['checkpoint_dir']+'/'):
 result=m['verify_restore'](c/'step1-recovery-receipt.json',uri,1,r['recipe_hash'],r['data_hash'],r['run_id']);assert result['optimizer_step']==1
try:m['verify_restore'](c/'step1-recovery-receipt.json',r['checkpoint_dir']+'-other',1,r['recipe_hash'],r['data_hash'],r['run_id'])
except ValueError:pass
else:raise AssertionError('Different checkpoint accepted')
print('PASS: optional trailing slash accepted; different checkpoint rejected; full committed receipt hash checked')
