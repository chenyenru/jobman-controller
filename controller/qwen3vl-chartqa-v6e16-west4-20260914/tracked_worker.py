#!/usr/bin/env python3
import hashlib, json, os, re, signal, socket, subprocess, sys, time
from pathlib import Path

ROOT = Path('/home/rebecca/qwen3vl-chartqa-v6e16-west4-20260914')
EXPERIMENT = 'qwen3vl-8b-chartqa-rlvr-20260912'
TRAINING_RUN = 'qwen3vl8b_chartqa_rlvr_v6e16_20260914T230108Z'
TOTAL = 222
STEP = re.compile(r'^INFO:qwen3vl\.grpo\.runner:\[step [0-9]+\] optimizer_step=([0-9]+)\b', re.M)
RESUME = re.compile(r'^INFO:qwen3vl\.grpo\.runner:\[resume\] restored total_updates=([0-9]+) rollout_step=', re.M)
URL = re.compile(r'https://wandb\.ai/[^\s]+/runs/[A-Za-z0-9_-]+')
worker, external_run_id = int(sys.argv[1]), sys.argv[2]
claim = os.environ['QWEN3VL_DEPLOYMENT_TOKEN']
status = ROOT / 'status' / f'worker-{worker}.json'
log = ROOT / 'logs' / f'{TRAINING_RUN}.worker-{worker}.log'
status.parent.mkdir(parents=True, exist_ok=True); log.parent.mkdir(parents=True, exist_ok=True)
started, child, last_step, wandb_url = time.time(), None, 0, None

def write(phase, state, exit_code=None):
    payload = {'schema_version': 1, 'attempt': 7, 'experiment_id': EXPERIMENT, 'external_run_id': external_run_id,
        'claim_sha256': hashlib.sha256(claim.encode()).hexdigest(), 'training_run_id': TRAINING_RUN,
        'worker': worker, 'host': socket.gethostname(), 'phase': phase, 'state': state,
        'wrapper_pid': os.getpid(), 'child_pid': child.pid if child else None, 'started_at': started,
        'updated_at': time.time(), 'optimizer_step': last_step, 'total_optimizer_steps': TOTAL,
        'exit_code': exit_code, 'wandb': ({'url': wandb_url, 'project': 'qwen3vl-8b-chartqa-rlvr',
        'run_name': TRAINING_RUN} if wandb_url else None), 'log_path': str(log)}
    tmp = status.with_suffix('.tmp'); tmp.write_text(json.dumps(payload, sort_keys=True)); os.chmod(tmp, 0o600); os.replace(tmp, status)

def refresh():
    global last_step, wandb_url
    try: data = log.read_bytes()[-2_000_000:].decode(errors='replace')
    except FileNotFoundError: return
    if 'CHARTQA_TRACKED_START' in data:
        data = data.rsplit('CHARTQA_TRACKED_START', 1)[-1]
    updates = STEP.findall(data) or RESUME.findall(data)
    if updates: last_step = max(last_step, int(updates[-1]))
    urls = URL.findall(data)
    if urls: wandb_url = urls[-1].rstrip('.,)')

def stop(signum, _frame):
    if child and child.poll() is None: child.send_signal(signum)

for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, stop)
write('STARTING', 'RUNNING')
with log.open('a', buffering=1) as stream:
    stream.write(f'CHARTQA_TRACKED_START utc={time.strftime("%FT%TZ", time.gmtime())} host={socket.gethostname()} worker={worker} run={TRAINING_RUN} attempt=7\n')
    child = subprocess.Popen([str(ROOT/'venv/bin/python'), '-u', '-m', 'qwen3vl.grpo', '--config', str(ROOT/'config.yaml')],
        cwd=os.environ['QWEN3VL_SOURCE'], stdout=stream, stderr=subprocess.STDOUT, env=os.environ.copy())
    while child.poll() is None:
        refresh(); write('TRAINING' if last_step else 'PREPARING', 'RUNNING'); time.sleep(15)
    rc = child.returncode
refresh(); write('SUCCEEDED' if rc == 0 else 'FAILED', 'SUCCEEDED' if rc == 0 else 'FAILED', rc)
with log.open('a') as stream: stream.write(f'CHARTQA_TRACKED_EXIT utc={time.strftime("%FT%TZ", time.gmtime())} worker={worker} rc={rc} optimizer_step={last_step}\n')
raise SystemExit(rc)
