#!/usr/bin/env python3
"""One tracked Gemma host-optimizer smoke, using the existing exclusive claim.

Run only after this target is released by its verified owner. The ordinary
launch path performs exact readiness, device idleness, and ownership checks.
No production continuation, capacity requests, or inference takeover.
"""
import json
import shlex
import time
from pathlib import Path

import launch_gemma_v6e8_smoke as base
from jobman.database import Database
from jobman.external import ExternalRuns

JOB = 'gemma4-base-grpo-v6e8-host-optimizer-smoke-20260916-r5'
base.JOB = JOB
base.OUTPUT = f'gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/{JOB}'
base.RECEIPT = base.ROOT / (JOB + '-launch.json')


def launch(saved):
    root = base.ROOT
    log = f'{root}/{JOB}.worker-0.log'
    status = f'{root}/{JOB}.worker-0.status.json'
    pid = f'{root}/{JOB}.worker-0.pid'
    env = dict(TPU_NAME=base.TPU, TPU_ZONE=base.ZONE, TPU_WORKER_COUNT='1',
               TPU_ACCELERATOR='v6e-8', JOBMAN_QUEUE_NAME=base.QUEUE,
               JOB_ID=JOB, ATTEMPT='1', GRPO_WORKER='0',
               BUCKET_MOUNT='/home/rebecca/bucket', GRPO_SMOKE_ONLY='1',
               GEMMA_GRPO_HOST_OPTIMIZER='1', WANDB_ENTITY='yec01764',
               WANDB_PROJECT='gsm8k-grpo-maxtext-tunix', WANDB_MODE='online')
    args = [str(root/'tracked_entry.py'), '--log', log, '--status', status,
            '--run-id', saved['run_id'], '--job-id', JOB, '--worker', '0',
            '--total-steps', '1', '--wandb-project', env['WANDB_PROJECT'],
            '--wandb-run-name', JOB, '--', str(root/'external_entry.sh'),
            base.TPU, base.CONFIG, JOB, base.OUTPUT, '1', base.QUEUE, '8']
    command = ('set -eu; mkdir ' + shlex.quote(f'{root}/{JOB}.launch-once') + '; nohup env ' +
               shlex.join([f'{k}={v}' for k, v in env.items()] + args) +
               ' >/dev/null 2>&1 </dev/null & echo $! > ' + shlex.quote(pid))
    base.ssh('bash -lc ' + shlex.quote(command))
    time.sleep(5)
    base.ssh(f'test -s {shlex.quote(pid)} && kill -0 $(cat {shlex.quote(pid)})')
    ExternalRuns(Database()).observe(saved['claim_token'], 'RUNNING', detail=base.tracking('PROCESS_STARTED'))
    base.atomic_text(base.RECEIPT, json.dumps(dict(created_at=time.time(), run_id=saved['run_id'],
                    resource=base.RESOURCE, tpu=base.TPU, job_id=JOB, phase='PROCESS_STARTED'), indent=2)+'\n')
    print(base.RECEIPT.read_text())


def main():
    # Fail before staging or checkpoint reads if another workload owns the TPU.
    db = Database()
    if any(r['state'] in base.ACTIVE and
           (r['resource_id'] == base.RESOURCE or r['experiment_id'] == base.EXPERIMENT)
           for r in ExternalRuns(db).rows()):
        raise RuntimeError('TPU or experiment has an active claim; owner must release it first')
    proof = json.loads((base.ROOT/'host-offload-validation/result.json').read_text())
    if proof.get('status') != 'cpu-tests-passed':
        raise RuntimeError('CPU validation has not passed')
    for name, expected in proof['source_sha256'].items():
        if base.sha256(base.ROOT/name) != expected:
            raise RuntimeError(f'Validation invalidated by source change: {name}')
    location = base.run(['gcloud', 'storage', 'buckets', 'describe', 'gs://rebecca_east5',
                         '--format=value(location)'], True, 90).stdout.strip().lower()
    if location != base.ZONE.rsplit('-', 1)[0]:
        raise RuntimeError('Checkpoint bucket and target TPU region must match')
    base.launch = launch
    base.main()


if __name__ == '__main__':
    main()
