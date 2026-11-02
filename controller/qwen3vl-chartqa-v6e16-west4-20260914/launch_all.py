#!/usr/bin/env python3
import concurrent.futures
import json
import subprocess
import time

TPU = 'rebecca-jobman-europe-west4-v6e16-20260914-1'
PROJECT = 'vision-mix'
ZONE = 'europe-west4-a'
COORDINATOR = '10.164.0.63'
UNIT = 'qwen3vl-chartqa-v6e16-a7r5'
LAUNCHER = '/home/rebecca/qwen3vl-chartqa-v6e16-west4-20260914/launch_one.sh'

def ssh(worker, command, timeout=90):
    return subprocess.run([
        'gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', TPU,
        f'--project={PROJECT}', f'--zone={ZONE}', f'--worker={worker}',
        f'--command={command}',
    ], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)

deadline = int(time.time()) + 600
def launch(worker):
    command = (
        f'sudo -n systemd-run --unit={UNIT} --uid=rebecca '
        '--setenv=HOME=/home/rebecca --property=Type=exec --property=UMask=0077 '
        '--property=LimitNOFILE=1048576 --property=LimitMEMLOCK=infinity '
        f'--property=Restart=no --collect {LAUNCHER} {worker} {COORDINATOR} {deadline}'
    )
    return worker, ssh(worker, command)

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(launch, range(4)))

failed = [worker for worker, result in results if result.returncode]
if failed:
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda worker: ssh(worker, f'sudo -n systemctl stop {UNIT}.service', timeout=45), range(4)))
    raise SystemExit('transactional launch failed on workers ' + ','.join(map(str, failed)) + '; all partial services stopped')

print(json.dumps({'unit': UNIT, 'workers_started': [worker for worker, _ in results]}, sort_keys=True))
