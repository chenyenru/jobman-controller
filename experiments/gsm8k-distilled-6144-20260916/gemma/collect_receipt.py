"""Bounded receipt collection from the exact claimed SFT worker; no launch/stop."""
import argparse
import hashlib
import ipaddress
import json
from pathlib import Path
import shlex
import subprocess
import sys
from controller_receipts import ingest
from checkpoint_lifecycle import atomic
from regional_checkpoint import EXPERIMENT

ROOT = Path(__file__).resolve().parent
HOSTS = Path('/home/rebecca/.ssh/google_compute_known_hosts')
KEY = Path('/home/rebecca/.ssh/google_compute_engine')
STATUS = ROOT / 'worker-0.status.json'
RECEIPT = ROOT / 'checkpoint-index.json'


def validate_attempt(attempt, identity, run, node):
    if (attempt.get('identity') != identity or run.get('experiment_id') != EXPERIMENT
            or run.get('run_id') != attempt.get('run_id')
            or run.get('resource_id') != attempt.get('resource_id')
            or run.get('tpu_name') != identity.get('tpu_name')
            or run.get('state') not in {'LAUNCHING', 'RUNNING', 'UNKNOWN'}):
        raise ValueError('SFT attempt/claim identity changed; no collection attempted')
    if (identity.get('project') != 'vision-mix' or identity.get('zone') != 'us-east5-b'
            or identity.get('accelerator') != 'v6e-8'
            or node.get('state') != 'READY'
            or not attempt.get('cloud_node_id') or node.get('id') != attempt['cloud_node_id']
            or not attempt.get('cloud_create_time') or node.get('createTime') != attempt['cloud_create_time']
            or len(node.get('networkEndpoints', [])) != 1):
        raise ValueError('SFT physical worker identity/topology changed')


def read_capture(node):
    from jobman.board_probe import _known_host_aliases
    alias = _known_host_aliases(node, 1, HOSTS)[0]
    endpoint = node['networkEndpoints'][0]
    address = endpoint.get('accessConfig', {}).get('externalIp') or endpoint.get('ipAddress')
    ipaddress.ip_address(address)
    script = '''import json,pathlib
out={}
for key,path in PATHS.items():
 p=pathlib.Path(path)
 with p.open('rb') as stream:raw=stream.read(131073)
 if len(raw)>131072:raise ValueError('Tracked receipt exceeds bounded size')
 out[key]=json.loads(raw)
print(json.dumps(out))
'''.replace('PATHS', repr({'status': str(STATUS), 'receipt': str(RECEIPT)}))
    result = subprocess.run([
        'ssh', '-i', str(KEY), '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
        '-o', 'UpdateHostKeys=no', '-o', 'IdentitiesOnly=yes', '-o', 'UserKnownHostsFile=' + str(HOSTS), '-o', 'HostKeyAlias=' + alias,
        '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2',
        'rebecca@' + address, 'python3 -c ' + shlex.quote(script)],
        capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError('Exact-worker receipt read failed: ' + result.stderr[-1000:])
    if len(result.stdout) > 270000:
        raise ValueError('Worker capture exceeds bound')
    return json.loads(result.stdout)


def read_fenced_capture(attempt, transport):
    binding=transport.binding
    for source,target in [('run_id','run_id'),('resource_id','resource_id'),('identity','identity'),
                          ('cloud_node_id','node_id'),('cloud_create_time','created_at')]:
        if attempt.get(source)!=binding.get(target):
            raise ValueError('Receipt transport differs from exact saved attempt')
    script="""import json,pathlib
out={}
for key,path in PATHS.items():
 with pathlib.Path(path).open('rb') as stream:raw=stream.read(131073)
 if len(raw)>131072:raise ValueError('Tracked receipt exceeds bounded size')
 out[key]=json.loads(raw)
print(json.dumps(out))
""".replace('PATHS',repr({'status':str(STATUS),'receipt':str(RECEIPT)}))
    # Transport verifies exclusive claim, shard fence, physical node and SSH
    # trust both before and after the read. A failure prevents ingestion.
    raw=transport.ssh('python3 -c '+shlex.quote(script),timeout=60)
    if len(raw)>270000:raise ValueError('Worker capture exceeds bound')
    return json.loads(raw)


def collect(attempt, index_path):
    from sft_transport import for_claim
    transport=for_claim(attempt['run_id'])
    capture=read_fenced_capture(attempt,transport)
    identity=transport.binding['identity']
    recipe_hash = hashlib.sha256((ROOT / 'recipe.json').read_bytes()).hexdigest()
    data_hash = json.loads((ROOT / 'data/manifest.json').read_text())['train_jsonl_sha256']
    record = ingest(capture, expected_run_id=attempt['run_id'], expected_identity=identity,
                    recipe_hash=recipe_hash, data_hash=data_hash, index_path=index_path)
    atomic(ROOT / 'controller-receipt-capture.json', capture)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--index', type=Path, default=ROOT / 'controller-checkpoint-index.json')
    args = parser.parse_args()
    record = collect(json.loads(args.attempt.read_text()), args.index)
    print(json.dumps({k: record[k] for k in ('optimizer_step', 'manifest_uri', 'indexed_at')}))
