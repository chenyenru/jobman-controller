"""Eval-host job runner: evaluates queue/*.json in order, one process per job.

Each job's weights are prepared first: 'base' converts the pinned public HF
model once; 'local' is a path already on this host; 'hf' downloads a published
weights archive and verifies its sha256. New jobs dropped into queue/ are
picked up while running. A job that fails twice more is set aside and the
queue continues; results already saved are kept.
"""
import fcntl, glob, hashlib, json, os, pathlib, shutil, signal, subprocess, sys, tarfile, time, urllib.request

R = pathlib.Path(__file__).parent
T = '/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5'
MAX_ATTEMPTS = 3


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix('.tmp'); t.write_text(json.dumps(x, indent=2)); t.replace(p)


def status(**kw): save(R / 'runner-status.json', dict(at=time.time(), pid=os.getpid(), **kw))


def env():
    e = os.environ.copy()
    e.update(HOME='/home/rebecca', JAX_PLATFORMS='tpu', NEW_MODEL_DESIGN='1', MAXTEXT_ROOT=T + '/maxtext', TOKENIZERS_PARALLELISM='false',
             PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    return e


def prepare_base(job):
    target = R / job['checkpoint']['path']
    if (target / '_METADATA').exists(): return
    rev = json.loads((R / 'models-metadata.json').read_text())['sha']
    code = ("from huggingface_hub import snapshot_download;snapshot_download('Qwen/Qwen3-4B-Base',revision='%s',local_dir='%s',token=False,max_workers=4)"
            % (rev, R / 'model-hf'))
    e = env(); e.update(HF_HUB_OFFLINE='0', JAX_PLATFORMS='cpu')
    subprocess.run([T + '/venv/bin/python', '-c', code], env=e, check=True)
    out = R / 'checkpoint-base-conversion'
    subprocess.run([T + '/venv/bin/python', '-m', 'maxtext.checkpoint_conversion.to_maxtext', T + '/maxtext/src/maxtext/configs/base.yml',
                    'model_name=qwen3-4b', 'base_output_directory=' + str(out), 'hardware=cpu', 'skip_jax_distributed_system=True',
                    'scan_layers=False', 'async_checkpointing=False', '--hf_model_path', str(R / 'model-hf')], env=dict(e, TRANSFORMERS_OFFLINE='1'), check=True)
    items = next(out.rglob('items'))
    target.parent.mkdir(parents=True, exist_ok=True); items.rename(target)


def prepare_hf(job):
    c = job['checkpoint']; target = R / c['path']
    if (target / '_METADATA').exists(): return
    tmp = R / 'download.partial'; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    digest = hashlib.sha256(); size = 0
    with urllib.request.urlopen(c['url'], timeout=120) as r, (tmp / 'weights.tar').open('wb') as f:
        while chunk := r.read(1 << 22):
            digest.update(chunk); size += len(chunk); f.write(chunk)
    if digest.hexdigest() != c['sha256'] or size != c['bytes']:
        raise RuntimeError('Weights archive digest mismatch for ' + job['label'])
    with tarfile.open(tmp / 'weights.tar') as t:
        for m in t.getmembers():
            if m.name.startswith('/') or '..' in pathlib.PurePosixPath(m.name).parts: raise RuntimeError('Unsafe member ' + m.name)
        t.extractall(tmp / 'x')
    src = next(p.parent for p in (tmp / 'x').rglob('_METADATA'))
    target.parent.mkdir(parents=True, exist_ok=True); src.rename(target); shutil.rmtree(tmp)


def devices_idle():
    d = glob.glob('/dev/vfio/[0-9]*'); p = subprocess.run(['sudo', '-n', 'fuser', *d], capture_output=True, text=True)
    return len(d) == 8 and p.returncode == 1 and not p.stdout.strip()


def run_job(path, log):
    """Run one job in its own process group; kill the whole group afterwards, since
    evaluate_paper exits with os._exit and vLLM's EngineCore child would otherwise keep the TPU."""
    for _ in range(60):
        if devices_idle(): break
        time.sleep(10)
    else:
        raise RuntimeError('TPU devices still busy before job start')
    proc = subprocess.Popen([T + '/venv/bin/python', '-u', str(R / 'evaluate_paper.py'), str(path)], env=env(), stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    try:
        return proc.wait()
    finally:
        try: os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        for _ in range(30):
            if devices_idle(): break
            time.sleep(2)


def done(job): return json.loads((R / 'results' / job['label'] / 'progress.json').read_text()).get('phase') == 'COMPLETE' \
    if (R / 'results' / job['label'] / 'progress.json').exists() else False


def main():
    lock = (R / 'runner.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempts = json.loads((R / 'runner-attempts.json').read_text()) if (R / 'runner-attempts.json').exists() else {}
    while True:
        jobs = sorted((json.loads(p.read_text()) for p in (R / 'queue').glob('*.json')), key=lambda j: (j['order'], j['label']))
        pending = [j for j in jobs if not done(j) and attempts.get(j['label'], 0) < MAX_ATTEMPTS]
        if not pending:
            status(phase='IDLE', done=[j['label'] for j in jobs if done(j)], set_aside=[k for k, v in attempts.items() if v >= MAX_ATTEMPTS])
            time.sleep(30); continue
        job = pending[0]; status(phase='PREPARING_WEIGHTS', label=job['label'])
        try:
            {'base': prepare_base, 'hf': prepare_hf, 'local': lambda j: None}[job['checkpoint']['source']](job)
            assert (R / job['checkpoint']['path'] / '_METADATA').exists(), 'weights missing'
            path = R / 'queue-active.json'; save(path, job)
            status(phase='EVALUATING', label=job['label'])
            out = R / 'results' / job['label']; out.mkdir(parents=True, exist_ok=True)
            with (out / 'worker.log').open('ab') as log:
                rc = run_job(path, log)
            if rc != 0: raise RuntimeError('evaluate_paper exited %d' % rc)
        except Exception as exc:
            attempts[job['label']] = attempts.get(job['label'], 0) + 1; save(R / 'runner-attempts.json', attempts)
            status(phase='JOB_FAILED', label=job['label'], attempts=attempts[job['label']], error=str(exc)[-800:])
            time.sleep(60)


if __name__ == '__main__':
    main()
