"""Read exact completed evaluation artifacts; no workload or cloud mutations."""
import base64
import json
import shlex
import subprocess
import urllib.request
from pathlib import Path

ROOT = '/home/rebecca/gemma3-it-sft609-heldout-sampled-k1-603b8062'
DEST = Path('/home/rebecca/.local/state/jobman/external-artifacts/gemma3-it-sft609-heldout-sampled-k1-20260907/completed-standalone')
NAMES = ('checkpoint-provenance.json', 'generation-manifest.json', 'metrics.json', 'generations.jsonl', 'scored.parquet')

def main():
    request = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone', headers={'Metadata-Flavor': 'Google'})
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.read().decode().split('/')[-1].rsplit('-', 1)[0] == 'us-east5'
    code = '''import base64,json,subprocess,urllib.request
import pyarrow.parquet as pq
from pathlib import Path
root=Path(ROOT)
request=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(request,timeout=10).read().decode().split('/')[-1]=='us-east5-b'
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
assert (root/'status').read_text().strip()=='SUCCEEDED'
files={}
for name in NAMES:
 p=root/'output'/name
 assert p.resolve()==p and p.stat().st_size<32*1024*1024
 files[name]=base64.b64encode(p.read_bytes()).decode()
files['scored.json']=base64.b64encode(json.dumps(pq.read_table(root/'output/scored.parquet').to_pylist(),default=str).encode()).decode()
print('RESULT='+json.dumps(files))
'''
    result = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', 'rebecca-jobman-olmo3-v6e8-retry4-east5b-20260826-3', '--project=vision-mix', '--zone=us-east5-b', '--worker=0', '--command=/home/rebecca/.venvs/gemma-aime24-k1/bin/python -c '+shlex.quote('ROOT='+repr(ROOT)+'\nNAMES='+repr(NAMES)+'\n'+code)], check=True, capture_output=True, text=True, timeout=90)
    files = json.loads(next(line[7:] for line in result.stdout.splitlines() if line.startswith('RESULT=')))
    DEST.mkdir(parents=True, exist_ok=True)
    for name, encoded in files.items():
        data = base64.b64decode(encoded, validate=True)
        target = DEST/name
        if target.exists():
            assert target.read_bytes() == data, 'Immutable artifact collision'
        else:
            with target.open('xb') as stream:
                stream.write(data)
    print(DEST)

if __name__ == '__main__':
    main()
