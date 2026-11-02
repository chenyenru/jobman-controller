#!/home/rebecca/.venvs/jobman-v4/bin/python
"""One read-only status sweep of rebecca's experiments (user, 2026-10-23: "make one status command").

Prints, with evidence ages:
  - controller health: disk free, the TPU recovery service (liveness, status age, code_sha vs disk);
  - every ACTIVE Jobman experiment: pool placement, phase, latest measured step/progress, failures;
  - the us-east5 pool order and per-run placement;
  - rebecca TPUs per zone (queued-resource state and node state);
  - registered side trials (NRP teacher trial).
`--json` prints the same data as one JSON object (used by the hourly digest to diff runs).
Sources beyond the Jobman board live in sources.json next to this file; add a run there when it starts.
Nothing here writes, claims or lists buckets.
"""
import argparse, concurrent.futures, hashlib, importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOW = time.time()
VENV_PY = '/home/rebecca/.venvs/jobman-v4/bin/python'
BOARD = '/home/rebecca/.codex/skills/jobman-run-status/scripts/board_status.py'
RECOVERY = Path('/home/rebecca/queue-recovery-20260914')
RECOVERY_CODE = ['recover_all_ongoing.py', 'recover_v6e32.py', 'concurrent_recovery.py',
                 'replacement_recovery.py', 'cloud_preemption_adapter.py']


def age(ts):
    if not ts: return None
    return round(NOW - float(ts))


def fmt_age(s):
    if s is None: return '?'
    if s < 120: return f'{s}s'
    if s < 7200: return f'{s // 60}m'
    return f'{s / 3600:.1f}h'


def read_json(p):
    try: return json.loads(Path(p).read_text())
    except (OSError, ValueError): return None


def last_json_line(p, max_bytes=200_000):
    try:
        with open(p, 'rb') as f:
            f.seek(0, 2); n = f.tell(); f.seek(max(0, n - max_bytes))
            lines = f.read().decode(errors='replace').splitlines()
    except OSError: return None
    for line in reversed(lines):
        line = line.strip()
        if line.startswith('{'):
            try: return json.loads(line)
            except ValueError: continue
    return None


def unit_state(unit):
    if not unit: return None
    r = subprocess.run(['systemctl', '--user', 'is-active', unit], text=True, capture_output=True)
    return r.stdout.strip()


# ---------- sources ----------

def rlvr(src):
    d = Path(src['dir']); ctl = last_json_line(d / 'controller.log') or {}
    w = read_json(d / 'workers-latest.json') or {}
    ws = ((w.get('workers') or [{}])[0].get('status') or {})
    # A newer attempt that has not stepped yet resets workers-latest; fall back to the controller's last measured step.
    cs = read_json(d / 'controller-state.json') or {}
    step = ws.get('optimizer_step') or ctl.get('optimizer_step') or cs.get('last_optimizer_step')
    return dict(phase=ctl.get('phase'), step=step,
                total=src.get('total'), worker_phase=ws.get('phase'), evidence_age=age(w.get('at')),
                error=ctl.get('error'))


def supervisor(src):
    d = Path(src['dir']); s = read_json(d / 'supervisor-status.json') or {}
    step = s.get('optimizer_step'); total = s.get('total_optimizer_steps')
    if step is None and isinstance(s.get('progress'), dict):
        pr = s['progress']
        step, total = pr.get('completed', pr.get('jobs_done')), pr.get('total', pr.get('jobs_total'))
    out = dict(phase=s.get('phase'), step=step, total=total or src.get('total'), evidence_age=age(s.get('at')),
               failures_without_progress=s.get('failures_without_progress'), reason=s.get('reason'))
    if s.get('verified_checkpoints') is not None: out['verified_checkpoints'] = s['verified_checkpoints']
    if s.get('placements') is not None: out['placements'] = len(s['placements'])
    return out


def nrp(src):
    d = Path(src['dir']); models = {}
    for m in sorted((d / 'models').iterdir()):
        resp = m / 'responses'
        if not resp.is_dir(): continue
        n = sum(1 for _ in resp.iterdir())
        st = read_json(m / 'status.json') or {}
        models[m.name] = dict(done=n, total=src.get('total', 200), unit=unit_state(f'nrp-distill-{m.name}.service'),
                              blocker=st.get('blocker'))
    return dict(models=models)


KINDS = dict(rlvr=rlvr, supervisor=supervisor, nrp=nrp)


# ---------- cloud ----------

def zone_tpus(zone):
    def run(args):
        r = subprocess.run(['gcloud', 'compute', 'tpus', *args, '--zone', zone, '--format=json'],
                           text=True, capture_output=True, timeout=90)
        if r.returncode: raise RuntimeError(r.stderr.strip()[-300:])
        return json.loads(r.stdout or '[]')
    try:
        qrs = [q for q in run(['queued-resources', 'list']) if 'rebecca' in q['name'].rsplit('/', 1)[-1]]
        nodes = [n for n in run(['tpu-vm', 'list']) if 'rebecca' in n['name'].rsplit('/', 1)[-1]]
    except Exception as e:  # noqa: BLE001 - reported, never fatal
        return dict(error=str(e))
    qr_states = {}
    for q in qrs:
        s = q.get('state', {}).get('state', '?'); qr_states[s] = qr_states.get(s, 0) + 1
    node_list = [dict(name=n['name'].rsplit('/', 1)[-1], type=n.get('acceleratorType'), state=n.get('state'),
                      health=n.get('health')) for n in nodes]
    return dict(queued=qr_states, nodes=node_list)


# ---------- controller ----------

def egress_summary():
    """vis-della's GCP egress meter; None on a controller that has never metered anything (the old controller's reads are free)."""
    path = Path(__file__).resolve().parent.parent / 'egress' / 'egress_meter.py'
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location('egress_meter', path)
    em = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em)
    return em.summary()


def controller():
    du = shutil.disk_usage('/')
    st = read_json(RECOVERY / 'recover-all-ongoing-status.json') or {}
    h = hashlib.sha256()
    for name in RECOVERY_CODE: h.update(name.encode() + b'\0' + (RECOVERY / name).read_bytes())
    disk_sha = h.hexdigest()[:16]
    running_sha = (st.get('controller') or {}).get('code_sha')
    return dict(disk_free_gb=round(du.free / 2**30, 1), disk_used_pct=round(100 * du.used / du.total), egress=egress_summary(),
                recovery=dict(unit=unit_state('jobman-all-ongoing-recovery.service'),
                              status_age=age(st.get('checked_at')), targets=st.get('target'),
                              code_sha=running_sha, code_sha_matches_disk=running_sha == disk_sha))


def board():
    r = subprocess.run([VENV_PY, BOARD], text=True, capture_output=True, timeout=180)
    try: data = json.loads(r.stdout)
    except ValueError: return dict(error=(r.stderr or r.stdout).strip()[-300:])
    exps = [dict(id=e['experiment_id'], activity=(e.get('activity') or {}).get('label'),
                 resource=e.get('resource_id')) for e in data.get('experiments', []) if e.get('lifecycle') == 'ACTIVE']
    return dict(active=exps, snapshot_age=round(data.get('snapshot_age_seconds') or 0))


def collect():
    cfg = read_json(HERE / 'sources.json')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        zones = {z: pool.submit(zone_tpus, z) for z in cfg['zones']}
        b = pool.submit(board)
        ctl = controller()
        pools = {}
        for name, p in cfg['pools'].items():
            pj = read_json(p['pool_json']) or {}
            state = {}
            for run in pj.get('runs', {}):
                s = read_json(Path(p['state_dir']) / f'{run}.json') or {}
                state[run] = dict(placed=s.get('placed'), target=s.get('target'), waiting=s.get('waiting'),
                                  held=s.get('held') or [], age=age(s.get('at')))
            pools[name] = dict(priority=pj.get('priority'), runs=state)
        runs = {}
        for name, src in cfg['runs'].items():
            try: runs[name] = dict(experiment=src.get('experiment'), unit=unit_state(src.get('unit')),
                                   **KINDS[src['kind']](src))
            except Exception as e:  # noqa: BLE001
                runs[name] = dict(error=repr(e)[:300])
        bd = b.result()
        return dict(at=NOW, controller=ctl, board=bd, pools=pools, runs=runs,
                    tpus={z: f.result() for z, f in zones.items()})


# ---------- text ----------

def text(d, cfg):
    out = []; c = d['controller']; r = c['recovery']
    out.append(f"Status at {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(d['at']))}")
    warn = []
    if c['disk_free_gb'] < 8: warn.append(f"LOW DISK {c['disk_free_gb']} GB free")
    if r['unit'] != 'active' or r['status_age'] is None or r['status_age'] > 300 or not r['code_sha_matches_disk']:
        warn.append('RECOVERY SERVICE UNHEALTHY')
    out.append(f"Controller: disk {c['disk_free_gb']} GB free ({c['disk_used_pct']}% used); TPU recovery "
               f"{r['unit']}, status {fmt_age(r['status_age'])} old, {r['targets']} targets, code "
               f"{'current' if r['code_sha_matches_disk'] else 'STALE vs disk'}" + (f"  !! {'; '.join(warn)}" if warn else ''))
    e = c.get('egress')
    if e:
        warn_e = ([f"OVER THE DAILY CAP: supervisor SSH refused until 00:00 UTC; top source {e['top_source']}"] if e['over_cap'] else []) + (
            [f"over target two days running; top source {e['top_source']}"] if e['over_target_two_days'] else [])
        out.append(f"Egress: today {e['today_bytes'] / 10**6:.0f} MB, yesterday {e['yesterday_bytes'] / 10**6:.0f} MB (target {e['target'] // 10**6}, cap {e['cap'] // 10**6})"
                   + (f"  !! {'; '.join(warn_e)}" if warn_e else ''))
    out.append('')
    placement = {}
    for pname, p in d['pools'].items():
        out.append(f"Pool {pname}: priority {' > '.join(p['priority'] or [])}")
        for run, s in p['runs'].items(): placement[run] = s
    out.append('')
    hdr = f"{'run':<7} {'TPU':<34} {'phase':<24} {'progress':<14} {'evidence':<9} note"
    out.append(hdr); out.append('-' * len(hdr))
    for name, s in d['runs'].items():
        if 'models' in s: continue
        pl = placement.get(name, {})
        # Multi-slot runs (VEROSFT) leave target empty and list their slots in held.
        tpu = pl.get('target') or ', '.join(pl.get('held') or []) or ('waiting' if pl.get('waiting') else '-')
        if not pl.get('target') and pl.get('held') and pl.get('waiting'): tpu += ' (+waiting)'
        prog = '-' if s.get('step') is None else f"{s['step']}/{s.get('total') or '?'}"
        notes = []
        if s.get('unit') not in (None, 'active'): notes.append(f"unit {s['unit']}")
        f = s.get('failures_without_progress')
        if isinstance(f, dict): f = sum(v for v in f.values() if isinstance(v, int))
        if f: notes.append(f"{f} failure(s) w/o progress")
        if s.get('error'): notes.append(str(s['error'])[:80])
        out.append(f"{name:<7} {tpu:<34} {str(s.get('phase')):<24} {prog:<14} {fmt_age(s.get('evidence_age')):<9} {'; '.join(notes)}")
    known = {src.get('experiment') for src in cfg['runs'].values()}
    others = [e for e in d['board'].get('active', []) if e['id'] not in known]
    if others:
        out.append('')
        out.append('Other ACTIVE Jobman experiments (board only):')
        for e in others: out.append(f"  {e['id']}: {e['activity']}")
    out.append('')
    out.append('TPUs (rebecca only):')
    for z, t in d['tpus'].items():
        if 'error' in t: out.append(f"  {z}: ERROR {t['error'][:120]}"); continue
        q = ', '.join(f"{v} {k}" for k, v in sorted(t['queued'].items())) or 'none'
        nodes = ', '.join(f"{n['type']} {n['state']}" for n in t['nodes'] if n['state'] != 'READY')
        ready = [n['type'] for n in t['nodes'] if n['state'] == 'READY']
        out.append(f"  {z}: requests {q}; READY nodes: {', '.join(ready) or 'none'}" + (f"; other nodes: {nodes}" if nodes else ''))
    for name, s in d['runs'].items():
        if 'models' not in s: continue
        out.append('')
        # Smoke-only models (5 prompts, no unit running) are not part of the full trial.
        full = {m: v for m, v in s['models'].items() if v['done'] > 5 or v['unit'] == 'active'}
        done = sum(1 for m in full.values() if m['done'] >= m['total'])
        out.append(f"{name}: {done}/{len(full)} full runs complete")
        for m, v in full.items():
            if v['done'] < v['total'] or v['unit'] == 'active':
                out.append(f"  {m}: {v['done']}/{v['total']} (unit {v['unit']})" + (f" BLOCKER {v['blocker']}" if v['blocker'] else ''))
    return '\n'.join(out)


# ---------- digest ----------
# Meaningful changes only (AGENTS.md: notify on meaningful changes, completion, blockers). The previous snapshot is
# kept in digest-state.json; every run appends to digest-log.md whether or not anything is notified.
DONE_PHASES = {'COMPLETED', 'COMPLETE', 'DONE', 'FINISHED'}


def slots(pl):
    return pl.get('target') or ', '.join(pl.get('held') or []) or None


def digest_events(prev, cur):
    ev = []
    pc, cc = (prev or {}).get('controller', {}), cur['controller']
    if cc['disk_free_gb'] < 8 and not (pc and pc.get('disk_free_gb', 99) < 8):
        ev.append(f"Controller disk low: {cc['disk_free_gb']} GB free (a full disk halted TPU recovery on 10-23)")
    pe, ce = pc.get('egress') or {}, cc.get('egress') or {}
    if ce.get('over_cap') and not pe.get('over_cap'):
        ev.append(f"Controller egress over the {ce['cap'] // 10**6} MB daily cap: supervisor SSH refused until 00:00 UTC, TPU metadata and Jobman launches continue; top source {ce['top_source']}")
    if ce.get('over_target_two_days') and not pe.get('over_target_two_days'):
        ev.append(f"Controller egress over the {ce['target'] // 10**6} MB target two days running; top source {ce['top_source']} ({ce['top_bytes'] / 10**6:.0f} MB today)")
    rh = lambda r: r.get('unit') == 'active' and r.get('status_age') is not None and r['status_age'] <= 300 and r.get('code_sha_matches_disk')
    if not rh(cc['recovery']) and (not pc or rh(pc.get('recovery', {}))):
        ev.append(f"TPU recovery service unhealthy: {cc['recovery']}")
    placement = {}
    for p in cur['pools'].values(): placement.update(p['runs'])
    pplace = {}
    for p in (prev or {}).get('pools', {}).values(): pplace.update(p['runs'])
    for name, r in cur['runs'].items():
        o = (prev or {}).get('runs', {}).get(name, {})
        if 'models' in r:
            for m, v in r['models'].items():
                ov = o.get('models', {}).get(m, {})
                if v['done'] >= v['total'] > ov.get('done', 0): ev.append(f"{name} {m}: finished {v['done']}/{v['total']}")
                if v.get('blocker') and not ov.get('blocker'): ev.append(f"{name} {m}: BLOCKED {str(v['blocker'])[:100]}")
            continue
        step, ostep = r.get('step'), o.get('step')
        tot = r.get('total')
        if str(r.get('phase')).upper() in DONE_PHASES and str(o.get('phase')).upper() not in DONE_PHASES:
            ev.append(f"{name} COMPLETED at {step}/{tot}")
        elif tot and step is not None and step >= tot and (ostep or 0) < tot:
            ev.append(f"{name} reached its last step {step}/{tot}")
        pl, opl = placement.get(name, {}), pplace.get(name, {})
        if pl.get('placed') and not opl.get('placed'): ev.append(f"{name} placed on {slots(pl)}")
        if opl.get('placed') and not pl.get('placed') and str(r.get('phase')).upper() not in DONE_PHASES:
            ev.append(f"{name} lost its TPU {slots(opl)} (now {r.get('phase')}, last step {step})")
        if step is not None and ostep is None and o: ev.append(f"{name} measured its first step ({step})")
        f, of = r.get('failures_without_progress'), o.get('failures_without_progress')
        f = sum(v for v in f.values() if isinstance(v, int)) if isinstance(f, dict) else (f or 0)
        of = sum(v for v in of.values() if isinstance(v, int)) if isinstance(of, dict) else (of or 0)
        if f > of: ev.append(f"{name} failed without progress ({f} so far): {str(r.get('reason') or r.get('error') or r.get('phase'))[:120]}")
        if r.get('unit') not in (None, 'active') and o.get('unit') == 'active': ev.append(f"{name} supervisor unit is {r['unit']}")
        stalled = bool(pl.get('placed') and r.get('evidence_age') is not None and r['evidence_age'] > 3600)
        was = bool(opl.get('placed') and o.get('evidence_age') is not None and o['evidence_age'] > 3600)
        if stalled and not was: ev.append(f"{name} placed but no fresh evidence for {fmt_age(r['evidence_age'])}")
    return ev


def progress_line(cur):
    parts = []
    for name, r in cur['runs'].items():
        if 'models' in r:
            full = [v for v in r['models'].values() if v['done'] > 5 or v['unit'] == 'active']
            parts.append(f"{name} {sum(v['done'] >= v['total'] for v in full)}/{len(full)}")
        elif r.get('step') is not None: parts.append(f"{name} {r['step']}/{r.get('total') or '?'}")
        else: parts.append(f"{name} -")
    return ', '.join(parts)


def run_digest():
    state = HERE / 'digest-state.json'
    prev = read_json(state)
    cur = collect()
    ev = digest_events(prev, cur) if prev else ['Digest started (baseline snapshot).']
    stamp = time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(cur['at']))
    with open(HERE / 'digest-log.md', 'a') as f:
        f.write(f"\n## {stamp}\nprogress: {progress_line(cur)}\n" + ''.join(f"- {e}\n" for e in ev))
    tmp = state.with_suffix('.tmp'); tmp.write_text(json.dumps(cur, default=str)); tmp.replace(state)
    print(json.dumps(dict(at=stamp, notify=bool(ev), events=ev, progress=progress_line(cur))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--digest', action='store_true', help='diff against the last digest; print events as JSON')
    a = ap.parse_args()
    if a.digest: run_digest(); sys.exit(0)
    data = collect()
    print(json.dumps(data, indent=1, default=str) if a.json else text(data, read_json(HERE / 'sources.json')))
