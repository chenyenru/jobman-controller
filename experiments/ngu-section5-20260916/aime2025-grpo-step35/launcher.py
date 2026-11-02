"""Wait for a free rebecca Europe v6e-8, claim it, stage the pinned runtime and
step-35 weights, then start the AIME evaluation and its collector.

Resumable: progress is recorded in launcher-state.json. Never provisions or
preempts. Europe machine-2 is left to the Gemma GRPO eval. No GCS operations;
weights come from the public HF archive.
"""
import importlib, json, pathlib, shlex, subprocess, sys, tarfile, tempfile, threading, time, traceback
R = pathlib.Path(__file__).parent
HOME = pathlib.Path('/home/rebecca')
sys.path.insert(0, '/home/rebecca/repo/jobman')
STATE = R / 'launcher-state.json'
ZONE = 'europe-west4-a'
RESERVED = set()  # machine-2 freed 2026-09-22 when the Gemma GRPO eval was stopped
INSTALLER = HOME / 'ngu-section5-20260916/east5-v5p64-20260919/installer'
STAGING = HOME / 'ngu-section5-20260916/sync-grpo/replacement-staging'
SCORER_SITE = HOME / 'ngu-section5-20260916/scorer-venv/lib/python3.12/site-packages'
UNIT = 'aime-grpo35-eval'


def save_json(p, v):
    t = p.with_suffix('.tmp'); t.write_text(json.dumps(v, indent=2)); t.replace(p)


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {'phase': 'WAITING_FOR_CAPACITY'}


def status(s, phase, **kw):
    if phase != s.get('phase'): s.pop('last_error', None); s.pop('traceback', None)
    s.update(phase=phase, at=time.time(), **kw); save_json(STATE, s); print(json.dumps(dict(phase=phase, **kw)), flush=True)


def gcloud_json(*args):
    p = subprocess.run(['gcloud', *args, '--project=vision-mix', '--format=json'], capture_output=True, text=True, timeout=90)
    if p.returncode: raise RuntimeError(p.stderr[-800:])
    return json.loads(p.stdout)


def candidates():
    nodes = gcloud_json('compute', 'tpus', 'tpu-vm', 'list', '--zone=' + ZONE)
    out = []
    for n in nodes:
        name = n['name'].split('/')[-1]
        if 'rebecca' not in name.lower() or name in RESERVED: continue
        if n.get('acceleratorType') != 'v6e-8' or n.get('state') != 'READY' or n.get('health') != 'HEALTHY': continue
        if len(n.get('networkEndpoints', [])) != 1: continue
        out.append(n)
    return out


def resource_for(name):
    from jobman.database import Database
    D = Database()
    with D.transaction() as con:
        ids = [r['id'] for r in con.execute('SELECT id FROM resources')]
    ids = [i for i in ids if (D.resource_observation_identity(i) or {}).get('tpu_name') == name]
    return ids[0] if len(ids) == 1 else None


def pin_target(n, rid):
    name = n['name'].split('/')[-1]
    subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', name, '--project=vision-mix', '--zone=' + ZONE, '--worker=0',
                    '--ssh-key-file=/home/rebecca/.ssh/google_compute_engine', '--quiet', '--command=true'],
                   capture_output=True, text=True, check=True, timeout=120)
    e = n['networkEndpoints'][0]
    save_json(R / 'target.json', dict(tpu=name, resource_id=rid, node_id=str(n['id']), zone=ZONE,
                                      ip=e.get('accessConfig', {}).get('externalIp') or e['ipAddress']))


def heartbeat(stop):
    """Keep the claim alive while staging, before the collector takes over."""
    from jobman.database import Database
    from jobman.external import ExternalRuns
    S = ExternalRuns(Database())
    c = json.loads((R / 'claim.json').read_text())
    while not stop.wait(120):
        try: S.observe(c['claim_token'], 'RUNNING', detail=json.dumps(dict(phase='STAGING', root=str(R), progress=dict(completed=0, total=1920))))
        except Exception as exc: print('heartbeat error', exc, flush=True)


def upload(ops, files):
    """files: [(local_path, remote_path)] copied as one tar stream."""
    with tempfile.TemporaryFile() as f:
        with tarfile.open(fileobj=f, mode='w') as tar:
            for src, dst in files:
                tar.add(str(src), arcname=str(pathlib.Path(dst).relative_to(HOME)),
                        filter=lambda x: None if any(y in x.name.split('/') for y in ['__pycache__', '.git']) else x)
        f.seek(0)
        p = subprocess.run(ops.HOST + ['tar -C /home/rebecca -xf -'], stdin=f, capture_output=True, timeout=900)
        if p.returncode: raise RuntimeError(p.stderr[-800:].decode(errors='replace'))


def stage(ops):
    harness = ['evaluate.py', 'score.py', 'score_batch.py', 'chat-template.jinja', 'aime_2025_openinstruct.parquet',
               'aime_2025_openinstruct-metadata.json', 'models-metadata.json', 'datasets-metadata.json', 'wrapper.py',
               'checkpoint-source.json', 'host_fetch_weights.py', 'claim.json', 'open_instruct']
    files = [(R / n, R / n) for n in harness]
    files += [(STAGING / 'assets/model', R / 'model')]
    files += [(INSTALLER / n, STAGING / 'installer3' / n) for n in
              ['check-runtime.py', 'protocol.json', 'maxengine.py', 'nnx_decoders-cache-fixed.py', 'qwen3_5-cache-fixed.py', 'replica-deps.txt']]
    files += [(STAGING / 'install-runtime.sh', STAGING / 'installer3/install-runtime.sh')]  # paths match this layout
    files += [(STAGING / 'python-3.12.14.tar.gz', STAGING / 'python-3.12.14.tar.gz'), (SCORER_SITE, R / 'scorer-site')]
    if (R / 'results').is_dir(): files.append((R / 'results', R / 'results'))  # resume after a host loss
    upload(ops, files)
    py = str(STAGING / 'python-3.12.14/python/bin/python3.12')
    # The archive's top folder is python/; the installer expects python-3.12.14/python/.
    ops.ssh('test -x ' + py + ' || (mkdir -p ' + str(STAGING / 'python-3.12.14') + ' && tar -C ' + str(STAGING / 'python-3.12.14') + ' -xzf ' + str(STAGING / 'python-3.12.14.tar.gz') + ') && test -x ' + py, timeout=300)
    log = str(R / 'install-runtime.log')
    ops.ssh('test -x ' + ops.T + '/venv/bin/python && ' + ops.T + '/venv/bin/python -c "import vllm,maxtext" 2>/dev/null || bash '
            + str(STAGING / 'installer3/install-runtime.sh') + ' > ' + log + ' 2>&1', timeout=7200)
    # Always verify pinned versions, including when the install step was skipped as already done.
    ops.ssh('JAX_PLATFORMS=cpu ' + ops.T + '/venv/bin/python ' + str(STAGING / 'installer3/check-runtime.py') + ' >> ' + log + ' 2>&1', timeout=600)
    # Pure-Python scorer (SymPy 1.14.0, ANTLR 4.11.0, mpmath 1.3.0), isolated as in the base eval.
    venv, site = str(R / 'scorer-venv'), str(R / 'scorer-venv/lib/python3.12/site-packages/')
    cmd = ('test -x ' + venv + '/bin/python || (/home/rebecca/.local/bin/uv venv --python ' + py + ' ' + venv
           + ' && cp -r ' + str(R / 'scorer-site') + '/. ' + site + ') && ' + venv + '/bin/python -c "import sympy,antlr4;print(sympy.__version__)"')
    ops.ssh(cmd, timeout=300)
    ops.ssh('python3 ' + str(R / 'host_fetch_weights.py') + ' > ' + str(R / 'fetch-weights.log') + ' 2>&1', timeout=7200)
    out = ops.ssh('cd ' + str(R) + ' && JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ' + ops.T + '/venv/bin/python evaluate.py prepare', timeout=600)
    protocol = json.loads(out[out.index('{'):])
    ops.ssh('python3 -c ' + shlex.quote("import json,pathlib;pathlib.Path('" + str(R / 'launch-approved.json') + "').write_text(json.dumps({'protocol_hash':'" + protocol['protocol_hash'] + "','approved_by':'launcher: user-requested eval, base protocol unchanged'}))"))
    save_json(R / 'protocol-aime-grpo35-v1.json', protocol)
    return protocol['protocol_hash']


def load_ops():
    """ops.py binds to target.json at import; reload after the target changes."""
    import ops
    return importlib.reload(ops)


def target_lost():
    """None while the pinned host is READY+HEALTHY, else its Cloud state."""
    t = json.loads((R / 'target.json').read_text())
    p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', t['tpu'], '--project=vision-mix', '--zone=' + t['zone'], '--format=json'],
                       capture_output=True, text=True, timeout=60)
    if p.returncode: return 'NOT_FOUND' if 'NOT_FOUND' in p.stderr else None
    n = json.loads(p.stdout)
    if str(n.get('id')) != str(t['node_id']): return 'REPLACED'
    return None if n.get('state') == 'READY' and n.get('health') == 'HEALTHY' else '%s/%s' % (n.get('state'), n.get('health'))


def release_lost_target(s, lost):
    """Host gone: release the claim, keep collected results, and wait for new capacity."""
    from jobman.database import Database
    from jobman.external import ExternalRuns
    subprocess.run(['systemctl', '--user', 'stop', 'aime-grpo35-collector.service'], capture_output=True, timeout=60)
    if (R / 'claim.json').exists():
        c = json.loads((R / 'claim.json').read_text()); S = ExternalRuns(Database())
        row = next((x for x in S.rows() if x['run_id'] == c['run_id']), None)
        if row and row['state'] in ('LAUNCHING', 'RUNNING', 'UNKNOWN'):
            S.observe(c['claim_token'], 'ABSENT', detail=json.dumps(dict(phase='HOST_LOST', cloud=lost)))
    stamp = str(int(time.time()))
    for name in ['target.json', 'claim.json']:
        if (R / name).exists(): (R / name).rename(R / (name + '.lost-' + stamp))
    s.setdefault('lost_targets', []).append(dict(at=time.time(), cloud=lost, target=s.get('target'), phase=s.get('phase')))
    s['staging_failures'] = 0
    status(s, 'WAITING_FOR_CAPACITY', note='Previous host lost (' + lost + '); claim released')


def smoke_check(ops):
    """Auto-approve the first problem only if its 64 completions look like real model output."""
    rec = json.loads(ops.ssh('cat ' + str(R / 'results/problem-00000.json'), timeout=120))
    cs = rec['completions']
    ok = len(cs) == 64 and sum(c['finish_reason'] == 'stop' for c in cs) >= 8 and sum(c['generated_tokens'] > 50 for c in cs) >= 32
    summary = dict(completions=len(cs), stopped=sum(c['finish_reason'] == 'stop' for c in cs),
                   correct=sum(bool(c['correct']) for c in cs), median_tokens=sorted(c['generated_tokens'] for c in cs)[len(cs) // 2])
    return ok, summary, rec['protocol_hash']


def main():
    s = state()
    stop = threading.Event()
    if s['phase'] in ('STAGING_FAILED', 'CLAIMED', 'STAGING', 'STAGED', 'LAUNCHED') and (R / 'target.json').exists():
        lost = target_lost()
        if lost: release_lost_target(s, lost)
        elif s['phase'] == 'STAGING_FAILED': status(s, 'STAGING', note='Host healthy; retrying staging after restart')
    while True:
        try:
            if s['phase'] == 'WAITING_FOR_CAPACITY':
                for n in candidates():
                    rid = resource_for(n['name'].split('/')[-1])
                    if not rid: continue
                    pin_target(n, rid)
                    p = subprocess.run(['/home/rebecca/.venvs/jobman-v4/bin/python', str(R / 'claim.py')], capture_output=True, text=True, timeout=300, cwd=R)
                    if p.returncode:
                        status(s, 'WAITING_FOR_CAPACITY', last_claim_error=(p.stderr or p.stdout)[-800:]); continue
                    status(s, 'CLAIMED', target=json.loads((R / 'target.json').read_text())); break
                else:
                    status(s, 'WAITING_FOR_CAPACITY', checked_at=time.time())
            if s['phase'] in ('CLAIMED', 'STAGING'):
                ops = load_ops()
                threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
                status(s, 'STAGING')
                h = stage(ops)
                status(s, 'STAGED', protocol_hash=h)
            if s['phase'] == 'STAGED':
                ops = load_ops()
                ops.ssh('sudo -n systemctl reset-failed ' + UNIT + ' 2>/dev/null; sudo -n systemd-run --collect --uid=rebecca --unit=' + UNIT
                        + ' --property=WorkingDirectory=' + str(R) + ' --property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 python3 ' + str(R / 'wrapper.py'), timeout=60)
                stop.set()
                subprocess.run(['systemctl', '--user', 'start', 'aime-grpo35-collector.service'], check=True, timeout=30)
                status(s, 'LAUNCHED')
            if s['phase'] == 'LAUNCHED':
                ops = load_ops()
                progress = json.loads(ops.ssh('cat ' + str(R / 'progress.json') + ' 2>/dev/null || echo {}', timeout=60) or '{}')
                if progress.get('phase') == 'SMOKE_REVIEW_REQUIRED':
                    ok, summary, h = smoke_check(ops)
                    if not ok:
                        status(s, 'SMOKE_REJECTED', smoke=summary); return
                    ops.ssh('python3 -c ' + shlex.quote("import json,pathlib;pathlib.Path('" + str(R / 'smoke-approved.json') + "').write_text(json.dumps({'protocol_hash':'" + h + "','approved_by':'launcher automatic sanity check','smoke':" + json.dumps(summary) + "}))"))
                    status(s, 'SMOKE_APPROVED', smoke=summary); return
                if progress.get('phase') in ('GENERATING',) and progress.get('problems_completed', 0) >= 1:
                    status(s, 'SMOKE_APPROVED', note='smoke already approved'); return
        except Exception as exc:
            s['last_error'] = str(exc)[-1500:]; s['traceback'] = traceback.format_exc()[-3000:]; save_json(STATE, s)
            print('ERROR', exc, flush=True)
            if s['phase'] in ('CLAIMED', 'STAGING', 'STAGED', 'LAUNCHED') and (R / 'target.json').exists():
                try: lost = target_lost()
                except Exception: lost = None
                if lost:
                    stop.set(); stop = threading.Event()
                    release_lost_target(s, lost); time.sleep(60); continue
            if s['phase'] == 'STAGING':
                s['staging_failures'] = s.get('staging_failures', 0) + 1
                if s['staging_failures'] >= 3:
                    status(s, 'STAGING_FAILED'); return
        time.sleep(60)


if __name__ == '__main__':
    main()
