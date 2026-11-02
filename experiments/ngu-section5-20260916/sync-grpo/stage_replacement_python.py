import base64,hashlib,json,shlex,tarfile
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;source=Path('/home/rebecca/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu');archive=R/'replacement-staging/python-3.12.14.tar.gz'
if not archive.exists():
 with tarfile.open(archive,'w:gz',dereference=True) as tar:
  tar.add(source,arcname='python',filter=lambda item: None if '__pycache__' in Path(item.name).parts else item)
raw=archive.read_bytes();digest=hashlib.sha256(raw).hexdigest()
if len(raw)>64*1024**2:raise ValueError('Interpreter archive exceeds transport bound')
t=for_claim(json.loads((R/'replacement-attempt.json').read_text())['run_id'])
code=r'''
import base64,hashlib,io,json,os,pathlib,tarfile,sys,subprocess
q=json.load(sys.stdin);raw=base64.b64decode(q['payload'],validate=True)
if hashlib.sha256(raw).hexdigest()!=q['sha256']:raise ValueError('Python archive checksum differs')
root=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/python-3.12.14')
for p in [root,*root.parents]:
 if p.is_symlink():raise ValueError('Symlink python destination')
if root.exists():raise ValueError('Inspect existing interpreter before retry')
root.mkdir()
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tar:
 members=tar.getmembers()
 if len(members)>10000 or sum(m.size for m in members)>512*1024**2:raise ValueError('Python archive size exceeds bound')
 for member in members:
  parts=pathlib.PurePosixPath(member.name).parts
  if not parts or parts[0]!='python' or '..' in parts or not(member.isfile() or member.isdir()):raise ValueError('Unsafe Python archive member')
  target=root.joinpath(*parts)
  if member.isdir():target.mkdir(parents=True,exist_ok=True)
  else:
   target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('xb') as f:f.write(tar.extractfile(member).read())
   target.chmod(member.mode & 0o777)
version=subprocess.check_output([str(root/'python/bin/python3.12'),'--version'],text=True).strip()
if version!='Python 3.12.14':raise ValueError('Interpreter version differs')
receipt={'sha256':q['sha256'],'version':version,'path':str(root/'python/bin/python3.12')}
(root/'VERIFIED.json').write_text(json.dumps(receipt));print(json.dumps(receipt))
'''
result=json.loads(t.ssh('python3 -c '+shlex.quote(code),input=json.dumps({'payload':base64.b64encode(raw).decode(),'sha256':digest}),timeout=600));(R/'replacement-staging/python-receipt.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
