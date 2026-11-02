import copy, importlib.util, time
from pathlib import Path
spec = importlib.util.spec_from_file_location('st', Path(__file__).with_name('status.py')); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)

def snap(**kw):
    s = dict(controller=dict(disk_free_gb=20, recovery=dict(unit='active', status_age=5, code_sha_matches_disk=True)),
             pools={'p': {'runs': {'A': dict(placed=True, target='v6e32:0')}}},
             runs={'A': dict(phase='TRAINING', step=10, total=20, evidence_age=60, failures_without_progress=0, unit='active'),
                   'N': dict(models={'m': dict(done=150, total=200, unit='active', blocker=None)})})
    for k, v in kw.items(): s[k] = v
    return s

def test_quiet():
    a = snap(); assert st.digest_events(a, copy.deepcopy(a)) == []

def test_lost_tpu_failure_disk_recovery_nrp():
    a = snap(); b = copy.deepcopy(a)
    b['pools']['p']['runs']['A'] = dict(placed=False, waiting=True)
    b['runs']['A'].update(phase='PENDING_CAPACITY', failures_without_progress={'n1': 1})
    b['controller'] = dict(disk_free_gb=3, recovery=dict(unit='active', status_age=900, code_sha_matches_disk=True))
    b['runs']['N']['models']['m']['done'] = 200
    ev = ' | '.join(st.digest_events(a, b))
    for want in ('lost its TPU', 'failed without progress', 'disk low', 'recovery service unhealthy', 'finished 200/200'): assert want in ev, (want, ev)
    assert st.digest_events(b, copy.deepcopy(b)) == []  # level-triggered conditions fire once

def test_completion_and_stall():
    a = snap(); b = copy.deepcopy(a); b['runs']['A'].update(step=20)
    assert any('last step 20/20' in e for e in st.digest_events(a, b))
    c = copy.deepcopy(a); c['runs']['A']['evidence_age'] = 4000
    assert any('no fresh evidence' in e for e in st.digest_events(a, c))

def test_supervisor_jobs_progress(tmp_path):
    import json, time
    (tmp_path / 'supervisor-status.json').write_text(json.dumps(dict(at=time.time(), phase='RUNNING', placements=[{}], progress=dict(jobs_done=7, jobs_total=9))))
    r = st.supervisor(dict(dir=str(tmp_path)))
    assert (r['step'], r['total'], r['placements']) == (7, 9, 1)

def test_multi_slot_pool_run_names_held_slots():
    a = snap(pools={'p': {'runs': {'A': dict(placed=False, waiting=True)}}}); b = copy.deepcopy(a)
    b['pools']['p']['runs']['A'] = dict(placed=True, target=None, held=['east5:1'], waiting=True)
    assert 'A placed on east5:1' in st.digest_events(a, b)

def test_egress_cap_and_two_day_events_once():
    e = dict(today_bytes=0, yesterday_bytes=0, target=300 * 10**6, cap=10**9, over_cap=False, over_target_two_days=False, top_source='s', top_bytes=1)
    a = snap(); a['controller'] = dict(a['controller'], egress=e)
    b = copy.deepcopy(a); b['controller']['egress'].update(over_cap=True, over_target_two_days=True)
    ev = st.digest_events(a, b)
    assert sum('daily cap' in x for x in ev) == 1 and sum('two days' in x for x in ev) == 1
    assert st.digest_events(b, copy.deepcopy(b)) == []

def test_egress_summary_runs_and_text_shows_warning(tmp_path, monkeypatch):
    monkeypatch.setenv('EGRESS_STATE_DIR', str(tmp_path))
    assert st.egress_summary() is None
    (tmp_path / time.strftime('egress-%Y%m%d.tsv', time.gmtime())).write_text(f'2026-01-01T00:00:00Z\ts\t{10**9}\n')
    assert st.egress_summary()['over_cap'] is True
