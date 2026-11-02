import base64,hashlib,io,json,shlex,tarfile
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;S=R/'replacement-staging';old=json.loads((S/'latest.json').read_text());files={}
with tarfile.open(old['archive']) as tar:
 for m in tar.getmembers():files[m.name]=tar.extractfile(m).read()
for n in ['replacement_smoke.py','replacement_wrapper.py']:files[n]=(R/n).read_bytes()
archive=S/'recovery-runtime-sources.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
 for name,raw in sorted(files.items()):
  member=tarfile.TarInfo(name);member.size=len(raw);member.mode=0o600;tar.addfile(member,io.BytesIO(raw))
raw=archive.read_bytes();digest=hashlib.sha256(raw).hexdigest();t=for_claim(json.loads((R/'replacement-attempt.json').read_text())['run_id'])
code=r'''
import base64,hashlib,json,os,pathlib,sys
q=json.load(sys.stdin);raw=base64.b64decode(q['data'],validate=True)
if hashlib.sha256(raw).hexdigest()!=q['sha256']:raise ValueError('Provenance hash mismatch')
p=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo/runtime-sources.tar.gz')
if p.exists():
 if p.is_symlink() or p.read_bytes()!=raw:raise ValueError('Existing provenance differs')
else:
 with p.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
print(json.dumps({'path':str(p),'sha256':q['sha256']}))
'''
result=json.loads(t.ssh('python3 -c '+shlex.quote(code),input=json.dumps({'data':base64.b64encode(raw).decode(),'sha256':digest}),timeout=60));(S/'provenance-receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
