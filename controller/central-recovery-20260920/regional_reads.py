"""Exact GCS reads performed inside the bucket's own region.

Policy: no cross-region bucket reads. A bucket in this controller's region is
read here; any other region's bucket is read on that region's approved non-TPU
relay VM (config.json checkpoint_relays). The reader verifies the bucket's
location before touching an object, so a misconfigured relay fails closed.
"""
import json
import shlex
import subprocess
import sys
import urllib.request
from pathlib import Path

BUCKET_REGION = {'rebecca_east5': 'us-east5', 'rebecca_europe_west4': 'europe-west4', 'rebecca_central1': 'us-central1'}
CONFIG = Path(__file__).parent / 'config.json'

READER = '''import json,sys
from google.cloud import storage
q=json.load(sys.stdin);b=storage.Client(project='vision-mix').bucket(q['bucket']);b.reload()
assert b.location.lower()==q['region'],('refusing cross-region read',b.location,q['region'])
out={'exists':{},'text':{}}
for n in q['exists']:out['exists'][n]=b.blob(n).exists()
for n in q['read']:
 blob=b.get_blob(n);out['text'][n]=blob.download_as_text(timeout=30) if blob else None
print(json.dumps(out))
'''


def local_region():
    request = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',
                                     headers={'Metadata-Flavor': 'Google'})
    return urllib.request.urlopen(request, timeout=10).read().decode().split('/')[-1].rsplit('-', 1)[0]


def query(bucket, exists=(), read=(), run=subprocess.run, here=None):
    """Return {'exists': {name: bool}, 'text': {name: str|None}} read inside bucket's region."""
    region = BUCKET_REGION[bucket]
    payload = json.dumps(dict(bucket=bucket, region=region, exists=list(exists), read=list(read)))
    if region == (here or local_region()):
        args = [sys.executable, '-c', READER]
    else:
        relay = json.loads(CONFIG.read_text())['checkpoint_relays'][region]
        args = ['gcloud', 'compute', 'ssh', 'rebecca@' + relay['instance'], '--project=vision-mix',
                '--zone=' + relay['zone'], '--quiet', '--command=' + relay['python'] + ' -c ' + shlex.quote(READER)]
    p = run(args, input=payload, capture_output=True, text=True, timeout=300)
    if p.returncode:
        raise RuntimeError('Region-local read in %s failed: %s' % (region, (p.stderr or '')[-800:]))
    return json.loads(p.stdout.strip().splitlines()[-1])
