"""Stage one sealed runtime-source archive using an already fenced transport.

No credentials, checkpoint copies, extraction, environment install, or dispatch.
Staging never replaces a differing existing artifact. Transport checks ownership.
"""
import base64
import hashlib
import json
from pathlib import Path
import shlex

REMOTE_ROOT = '/home/rebecca/gsm8k-distilled-6144-20260916/gemma/worker-staging'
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
path=root/('payload-'+digest+'.tar')
if path.exists():
 if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Existing staging artifact differs')
else:
 fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
 with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
 fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
print(json.dumps({'path':str(path),'sha256':digest,'bytes':len(raw),'state':'PAYLOAD_ARCHIVE_STAGED_NOT_INSTALLED'}))
'''


def stage_payload(transport, receipt_path):
    receipt = json.loads(Path(receipt_path).read_text())
    archive = Path(receipt['payload'])
    if archive.is_symlink() or archive.stat().st_size > MAX_BYTES:
        raise ValueError('Invalid source archive')
    raw = archive.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != receipt['sha256']:
        raise ValueError('Local prepared source archive changed')
    validate_payload(archive, receipt)
    request = dict(root=REMOTE_ROOT, sha256=digest,
                   payload=base64.b64encode(raw).decode())
    response = json.loads(transport.ssh('python3 -c ' + shlex.quote(REMOTE),
                                      input=json.dumps(request), timeout=600))
    expected = REMOTE_ROOT + '/payload-' + digest + '.tar'
    if (response.get('path') != expected or response.get('sha256') != digest
            or response.get('bytes') != len(raw)):
        raise ValueError('Remote staging receipt differs')
    return dict(response, run_id=transport.binding['run_id'],
                node_id=transport.binding['node_id'])


def validate_payload(archive, receipt):
    import tarfile
    from seal_payload import FILES, ROOT
    with tarfile.open(archive) as tar:
        if tar.getnames() != [*FILES, 'payload-manifest.json'] or any(not m.isfile() for m in tar.getmembers()):
            raise ValueError('Unexpected payload member or file type')
        raw = tar.extractfile('payload-manifest.json').read()
        if hashlib.sha256(raw).hexdigest() != receipt['manifest_sha256']:
            raise ValueError('Payload manifest changed')
        manifest = json.loads(raw)
        if set(manifest['files']) != set(FILES):
            raise ValueError('Payload membership changed')
        for name in FILES:
            content = tar.extractfile(name).read()
            record = manifest['files'][name]
            local = ROOT / name
            if (len(content) != record['bytes'] or hashlib.sha256(content).hexdigest() != record['sha256']
                    or local.resolve() != local or local.read_bytes() != content):
                raise ValueError('Sealed payload no longer matches current recipe/code: '+name)


def main():
    import argparse
    from sft_transport import for_claim
    from prepare_attempt import ROOT
    from checkpoint_lifecycle import atomic
    parser=argparse.ArgumentParser(description='Stage sealed SFT archive on an existing exact trusted claim; no extraction or launch')
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    transport=for_claim(args.run_id)
    attempt=json.loads((ROOT/'controller-attempts'/f'{args.run_id}-restore0.json').read_text())
    binding=transport.binding
    for left,right in [('run_id','run_id'),('resource_id','resource_id'),('identity','identity'),('cloud_node_id','node_id'),('cloud_create_time','created_at')]:
        if str(attempt[left]) != str(binding[right]):
            raise ValueError('Prepared attempt no longer matches exact transport')
    receipt=stage_payload(transport, ROOT/'staging/latest.json')
    atomic(ROOT/'staging'/f'{args.run_id}-remote.json',receipt)
    print(json.dumps(receipt))

if __name__=='__main__':main()
