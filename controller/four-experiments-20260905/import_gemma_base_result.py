"""Import the completed standalone evaluation; never launch or stop a worker."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import urllib.request

from jobman.database import Database
from jobman.external import ExternalRuns

EXPERIMENT = 'gemma3-base-heldout-sampled-k1-20260907'
TPU = 'rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-3'
RESOURCE = 'olmo3-v6e8-retry4-east5b-20260826:2'
ROOT = '/home/rebecca/gemma-base-heldout-sampled-k1-20260907'
NAMES = ('checkpoint-provenance.json', 'generation-manifest.json', 'metrics.json',
         'generations.jsonl', 'scored.parquet')


def validate(files):
    if set(files) != set(NAMES):
        raise ValueError('Incomplete evaluation artifacts')
    provenance = json.loads(files['checkpoint-provenance.json'])
    manifest = json.loads(files['generation-manifest.json'])
    metrics = json.loads(files['metrics.json'])
    sha = hashlib.sha256(files['generations.jsonl']).hexdigest()
    if (provenance.get('model') != 'google/gemma-3-1b-pt'
            or provenance.get('revision') != 'fcf18a2a879aab110ca39f8bffbccd5d49d8eb29'
            or provenance.get('step') != 0 or provenance.get('k') != 1
            or provenance.get('expected_rows') != 445
            or manifest.get('run_id') != 'gemma-base-heldout-sampled-k1-20260907'
            or manifest.get('completed_rows') != 445 or manifest.get('status') != 'complete'
            or manifest.get('decoding') != 'sample' or manifest.get('seed') != 1234
            or manifest.get('generations_sha256') != sha
            or metrics.get('generations_sha256') != sha or metrics.get('total') != 445
            or manifest.get('validation_parquet_sha256') != metrics.get('validation_parquet_sha256')
            or manifest.get('validation_parquet_sha256') != 'be5dfae05b69d056c857add6fa3a416e15e7bbe90f7a8a15699fb29466d9e8e1'):
        raise ValueError('Evaluation provenance/count/hash mismatch')
    rows = [json.loads(line) for line in files['generations.jsonl'].splitlines() if line.strip()]
    if len(rows) != 445 or any(not isinstance(row, dict) for row in rows):
        raise ValueError('Expected exactly 445 generation records')
    return metrics


def collect():
    req = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',
                                 headers={'Metadata-Flavor':'Google'})
    with urllib.request.urlopen(req, timeout=10) as response:
        if response.read().decode().split('/')[-1].rsplit('-',1)[0] != 'us-east5':
            raise ValueError('Controller is not in the source region')
    code = '''import base64,json,os,subprocess,urllib.request
from pathlib import Path
root=Path(ROOT)
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().split('/')[-1]=='us-east5-b'
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
assert (root/'status').read_text().strip()=='SUCCEEDED'
for p in Path('/proc').iterdir():
 if not p.name.isdecimal() or p.name==str(os.getpid()):continue
 try:cmd=(p/'cmdline').read_bytes()
 except OSError:continue
 assert not (str(root).encode() in cmd and any(n in cmd for n in (b'base_'+b'run.py',b'base_'+b'launch.py'))), 'Evaluator still running'
files={}
for name in NAMES:
 p=root/'output'/name
 assert p.resolve()==p and p.stat().st_size<16*1024*1024
 files[name]=base64.b64encode(p.read_bytes()).decode()
print('RESULT='+json.dumps(files))
'''
    command = 'python3 -c '+shlex.quote('ROOT='+repr(ROOT)+'\nNAMES='+repr(NAMES)+'\n'+code)
    result = subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',TPU,
                             '--project=vision-mix','--zone=us-east5-b','--worker=0',
                             '--command='+command], capture_output=True, text=True, check=True, timeout=90)
    value = json.loads(next(line[7:] for line in result.stdout.splitlines() if line.startswith('RESULT=')))
    return {name:base64.b64decode(data, validate=True) for name,data in value.items()}


def import_result(db, files):
    import os
    metrics = validate(files)
    destination = db.root/'external-artifacts'/EXPERIMENT/'completed-standalone'
    destination.mkdir(parents=True, exist_ok=True)
    for name,data in files.items():
        path = destination/name
        if path.exists():
            if path.read_bytes() != data:raise ValueError('Immutable result collision')
        else:
            with path.open('xb') as stream:
                stream.write(data); stream.flush(); os.fsync(stream.fileno())
    store = ExternalRuns(db)
    existing = store.rows(EXPERIMENT)
    if any(r['state']=='SUCCEEDED' for r in existing):return metrics
    if existing:raise ValueError('Existing claim requires explicit reconciliation')
    db.register_experiment_shards(EXPERIMENT, ['heldout-445-sampled-k1-import'])
    run = store.claim(EXPERIMENT, 'heldout-445-sampled-k1-import', RESOURCE, expected_tpu_name=TPU)
    detail = dict(run_id=run['run_id'], phase='completed', imported_standalone=True,
                  original_run_id='gemma-base-heldout-sampled-k1-20260907',
                  progress=dict(completed=445,total=445), metrics=metrics)
    store.observe(run['claim_token'], 'SUCCEEDED', detail=json.dumps(detail),
                  output_uri=str(destination/'metrics.json'),
                  output_checksum=hashlib.sha256(files['metrics.json']).hexdigest())
    db.record_workload_heartbeat(EXPERIMENT, job_id=None, phase='completed', completed_units=445,
                                 total_units=445, detail='Verified completed standalone evaluation imported; no rerun.')
    db.set_experiment_lifecycle(EXPERIMENT, 'COMPLETED', note='445/445 verified predictions and scores retained on regional controller.')
    return metrics


if __name__ == '__main__':
    print(json.dumps(import_result(Database(), collect()), sort_keys=True))
