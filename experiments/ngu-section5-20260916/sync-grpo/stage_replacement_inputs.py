import base64,hashlib,json,shlex,tarfile
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;B=R.parent;S=R/'replacement-staging'
receipt=json.loads((S/'assets.json').read_text());files={}
for item in receipt['files']:
 raw=(S/'assets'/item['path']).read_bytes()
 if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Changed prepared data')
 files[item['path']]=raw
for name in ['chat-template.jinja','score.py','score_batch.py','upstream/open_instruct/math_utils.py','upstream/open_instruct/logger_utils.py']:
 files[name]=(B/name).read_bytes()
files['upstream/open_instruct/__init__.py']=b''
files['sync-grpo/protocol.json']=(R/'protocol.json').read_bytes()
files['sync-grpo/storage-authorization.json']=(R/'storage-authorization.json').read_bytes()
source_receipt=json.loads((S/'latest.json').read_text());raw=Path(source_receipt['archive']).read_bytes()
if hashlib.sha256(raw).hexdigest()!=source_receipt['sha256']:raise ValueError('Changed runtime archive')
with tarfile.open(source_receipt['archive']) as tar:
 for m in tar.getmembers():
  if not m.isfile() or Path(m.name).name!=m.name:raise ValueError('Invalid runtime source')
  files['sync-grpo/'+m.name]=tar.extractfile(m).read()
request={n:{'data':base64.b64encode(v).decode(),'sha256':hashlib.sha256(v).hexdigest()} for n,v in files.items()}
code=r'''
import base64,hashlib,json,os,pathlib,sys
R=pathlib.Path('/home/rebecca/ngu-section5-20260916');written=[]
for name,item in json.load(sys.stdin).items():
 parts=pathlib.PurePosixPath(name)
 if parts.is_absolute() or '..' in parts.parts:raise ValueError('Invalid input path')
 p=R/name
 for parent in [p,*p.parents]:
  if parent.is_symlink():raise ValueError('Symlink input destination')
 raw=base64.b64decode(item['data'],validate=True)
 if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Changed input hash')
 if p.exists():
  if p.read_bytes()!=raw:raise ValueError('Existing input differs')
 else:
  p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 written.append({'path':name,'sha256':item['sha256']})
print(json.dumps({'state':'INPUTS_STAGED','files':written}))
'''
t=for_claim(json.loads((R/'replacement-attempt.json').read_text())['run_id']);result=json.loads(t.ssh('python3 -c '+shlex.quote(code),input=json.dumps(request),timeout=600));(S/'inputs-receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps({'state':result['state'],'file_count':len(result['files'])}))
