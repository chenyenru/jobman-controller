"""Stage one sealed runtime-source archive using an already fenced transport.

No credentials, checkpoint copies, extraction, environment install, or dispatch.
Staging never replaces a differing existing artifact. Transport checks ownership.
"""
import base64
import hashlib
import json
from pathlib import Path
import shlex

REMOTE_ROOT = '/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging'
MAX_BYTES = 64 * 1024 * 1024
REMOTE = r'''
import base64,hashlib,json,os,pathlib,sys
request=json.load(sys.stdin)
raw=base64.b64decode(request['payload'],validate=True)
digest=hashlib.sha256(raw).hexdigest()
if len(raw)>67108864 or digest!=request['sha256']:raise ValueError('Staging checksum mismatch')
root=pathlib.Path(request['root'])
for p in reversed([root]+list(root.parents)):
 if p.is_symlink():raise ValueError('Symlink in staging path')
 if p.exists() and not p.is_dir():raise ValueError('Invalid staging parent')
root.mkdir(parents=True,exist_ok=True)
path=root/('runtime-sources-'+digest+'.tar.gz')
if path.exists():
 if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Existing staging artifact differs')
else:
 fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
 with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
 fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
print(json.dumps({'path':str(path),'sha256':digest,'bytes':len(raw),'state':'SOURCE_ARCHIVE_STAGED_NOT_INSTALLED'}))
'''


def stage_sources(transport, receipt_path):
    receipt = json.loads(Path(receipt_path).read_text())
    archive = Path(receipt['archive'])
    if archive.is_symlink() or archive.stat().st_size > MAX_BYTES:
        raise ValueError('Invalid source archive')
    raw = archive.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != receipt['sha256']:
        raise ValueError('Local prepared source archive changed')
    request = dict(root=REMOTE_ROOT, sha256=digest,
                   payload=base64.b64encode(raw).decode())
    response = json.loads(transport.ssh('python3 -c ' + shlex.quote(REMOTE),
                                      input=json.dumps(request), timeout=600))
    expected = REMOTE_ROOT + '/runtime-sources-' + digest + '.tar.gz'
    if (response.get('path') != expected or response.get('sha256') != digest
            or response.get('bytes') != len(raw)):
        raise ValueError('Remote staging receipt differs')
    return dict(response, run_id=transport.binding['run_id'],
                node_id=transport.binding['node_id'])
