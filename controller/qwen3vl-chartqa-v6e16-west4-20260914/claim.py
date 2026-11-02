#!/usr/bin/env python3
import json, os
from pathlib import Path

from jobman.database import Database
from jobman.external import ExternalRuns

EXPERIMENT = 'qwen3vl-8b-chartqa-rlvr-20260912'
SHARD = 'chartqa-train-one-pass-seed0'
RESOURCE = 'europe-west4-v6e16-20260914:0'
TPU = 'rebecca-jobman-europe-west4-v6e16-20260914-1'
OUT = Path('/home/rebecca/controller/qwen3vl-chartqa-v6e16-west4-20260914/claim.json')

db = Database()
runs = ExternalRuns(db)
active = [r for r in runs.rows() if r['state'] in {'LAUNCHING', 'RUNNING', 'UNKNOWN'}]
assert not any(r['resource_id'] == RESOURCE or r['experiment_id'] == EXPERIMENT for r in active), active
row = runs.claim(EXPERIMENT, SHARD, RESOURCE, expected_tpu_name=TPU)
payload = {k: row[k] for k in ('run_id', 'experiment_id', 'shard_id', 'claim_token', 'resource_id', 'tpu_name', 'zone', 'state', 'created_at')}
temp = OUT.with_suffix('.json.tmp')
temp.write_text(json.dumps(payload, sort_keys=True))
os.chmod(temp, 0o600)
os.replace(temp, OUT)
print(json.dumps({k: payload[k] for k in ('run_id', 'experiment_id', 'shard_id', 'resource_id', 'tpu_name', 'zone', 'state')}, sort_keys=True))
