"""Free only verified temporary validation copies after all-host full restore."""
import json
import shlex
from deploy import ROOT,ssh

def main():
    check=f'''
import socket
from pathlib import Path
root=Path({ROOT!r})
assert 'GEO3K_ALL_HOSTS_FULL_STATE_RESTORE_VALIDATED' in (root/'east5-restore-validation.log').read_text()
assert (root/'east5-pipeline.log').read_text().split('GEO3K_PHASE=')[-1].strip()=='production'
print('RESTORE_VERIFIED='+socket.gethostname())
'''
    result=ssh('python3 -c '+shlex.quote(check),capture_output=True,text=True)
    hosts=[line.split('=',1)[1] for line in result.stdout.splitlines() if line.startswith('RESTORE_VERIFIED=')]
    assert len(hosts)==8 and len(set(hosts))==8
    cleanup=f'''
import json,shutil,subprocess,urllib.request
from pathlib import Path
from google.cloud import storage
root=Path({ROOT!r})/'shared'
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {{'ext4','xfs','btrfs'}}
request=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={{'Metadata-Flavor':'Google'}})
assert urllib.request.urlopen(request,timeout=10).read().decode().endswith('/us-east5-b')
receipt=json.loads((root/'latest-durable-checkpoint.json').read_text())
assert receipt['region']=='us-east5' and receipt['bucket']=='rebecca_east5' and receipt['step']==1
assert receipt['object']=='qwen3vl-geo3k/20260905-east5-v6e32-r2/validation/checkpoint-000001.tar'
bucket=storage.Client().get_bucket(receipt['bucket'])
assert bucket.location=='US-EAST5' and bucket.location_type=='region'
blob=bucket.get_blob(receipt['object'])
assert blob is not None and str(blob.generation)==receipt['generation'] and blob.size==receipt['bytes']
assert blob.metadata['sha256']==receipt['sha256']
saved=root/'validation-durable-receipt.json'
if saved.exists():assert json.loads(saved.read_text())==receipt
else:
    with saved.open('x') as output:json.dump(receipt,output)
# Exact private scratch targets only. Logs, receipts, production checkpoints,
# and the restore-verified durable GCS archive are preserved.
for path in (root/'validation'/'1',root/'validation-restored'/'1'):
    assert path.resolve()==path and not path.is_symlink()
    if path.exists():shutil.rmtree(path)
print('TEMPORARY_VALIDATION_COPIES_REMOVED; durable gs://'+receipt['bucket']+'/'+receipt['object']+' retained')
'''
    ssh(ROOT+'/venv/bin/python -c '+shlex.quote(cleanup),worker=0)

if __name__=='__main__':main()
