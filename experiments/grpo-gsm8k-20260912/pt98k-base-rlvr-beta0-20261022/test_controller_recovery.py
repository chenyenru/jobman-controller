"""CPU tests of the controller's recovery paths (review fixes 2026-10-21); jobman venv, from the run directory.

Every Cloud, SSH, Jobman and bucket call is replaced by a fake: nothing here touches the TPU, the board or GCS, and the
controller's state file is never written.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import controller as C
REAL_STATUS = C.status
REAL_PUBLISH = C.publish_compile_cache
REAL_STOP = C.stop_workers
REAL_UNITS_ALIVE = C.units_alive

P = Path(__file__).parent
OLD, NEW = '1111', '2222'
NAME = 'projects/vision-mix/locations/us-east5-a/nodes/rebecca-jobman-east5-v5p64-extra-202609-rTEST'


def node(ident, state='READY', health='HEALTHY'):
  return dict(name=NAME, id=ident, state=state, health=health, acceleratorType='v5p-64', networkEndpoints=[{}] * 8)


@pytest.fixture(autouse=True)
def isolated_pool(monkeypatch, tmp_path_factory):
  """Every test gets its own copy of pool.json and intent directory: tests never touch the live pool state."""
  d = tmp_path_factory.mktemp('pool')
  (d / 'pool.json').write_text(C.POOL_FILE.read_text())
  monkeypatch.setattr(C, 'POOL_DIR', d)
  monkeypatch.setattr(C, 'POOL_FILE', d / 'pool.json')
  monkeypatch.setattr(C, 'units_alive', lambda: {'A', 'B', 'C'})
  return d


@pytest.fixture
def ctl(monkeypatch):
  events = dict(status=[], absent=[], stops=[])
  attempt = dict(node=node(OLD), resource_id=C.RID, claim=dict(run_id='a' * 32, claim_token='tok'), started_at=0.0)
  monkeypatch.setattr(C, 'STATE', dict(attempt=attempt, last_optimizer_step=49, failures_without_progress=0, history=[]))
  monkeypatch.setattr(C, 'save', lambda: None)
  monkeypatch.setattr(C, 'atomic', lambda p, v: None)
  # Never reach the real bucket from a test (2026-10-25: a latest-2 retention path called the real client); tests that
  # need storage install their own fake Client after this.
  import google.cloud.storage as gcs
  def no_real_gcs(*a, **k):
    raise RuntimeError('test tried to use the real GCS client')
  monkeypatch.setattr(gcs, 'Client', no_real_gcs)

  def status(phase, **kw):
    C.STATE.update(phase=phase, **kw)
    events['status'].append((phase, kw))
  monkeypatch.setattr(C, 'status', status)
  monkeypatch.setattr(C, 'observe_absence', lambda a, detail: events['absent'].append(detail) or {'state': 'LOST'})
  monkeypatch.setattr(C.GUARD, 'tick', lambda: None)
  monkeypatch.setattr(C, 'lifecycle', lambda: 'ACTIVE')
  monkeypatch.setitem(C.PLAN, 'siblings', [])   # never read the live sibling runs' state in tests
  def no_gcs():
    raise AssertionError('controller tests must not touch GCS')
  monkeypatch.setattr(C, 'cache_bucket', no_gcs)   # Codex cold-start review #5
  monkeypatch.setattr(C, 'publish_compile_cache', lambda a: dict(result='STUB'))
  return events


def describe_returns(monkeypatch, rc, out='', err=''):
  def run(cmd, **kw):
    assert cmd[:4] == ['gcloud', 'compute', 'tpus', 'tpu-vm'] and cmd[4] == 'describe', cmd
    return subprocess.CompletedProcess(cmd, rc, out, err)
  monkeypatch.setattr(C.subprocess, 'run', run)


def test_same_name_replacement_retires_the_attempt(ctl, monkeypatch):
  describe_returns(monkeypatch, 0, json.dumps(dict(id=NEW, state='READY')))
  C.observe_attempt(C.STATE['attempt'], [node(NEW)], 'ACTIVE')   # listing shows the name, but with the new instance ID
  assert 'attempt' not in C.STATE and C.STATE['phase'] == 'PENDING_RECOVERY' and C.STATE['replaced_by'] == NEW
  assert C.STATE['history'][-1]['node']['id'] == OLD and 'replaced' in ctl['absent'][-1]


def test_not_found_retires_and_unclear_describe_keeps(ctl, monkeypatch):
  describe_returns(monkeypatch, 1, err='ERROR: NOT_FOUND')
  C.observe_attempt(C.STATE['attempt'], [], 'ACTIVE')
  assert 'attempt' not in C.STATE
  C.STATE['attempt'] = C.STATE['history'].pop()
  describe_returns(monkeypatch, 1, err='ERROR: deadline exceeded')
  C.observe_attempt(C.STATE['attempt'], [], 'ACTIVE')
  assert 'attempt' in C.STATE and C.STATE['phase'] == 'OBSERVATION_UNAVAILABLE'


def test_unconfirmed_stops_keep_the_attempt_until_every_unit_is_down(ctl, monkeypatch):
  a = C.STATE['attempt']
  results = [['inactive'] * 7 + ['error: timed out'], ['inactive'] * 8]
  monkeypatch.setattr(C, 'stop_workers', lambda att: (all(s == 'inactive' for s in results[0]), results.pop(0)))
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: str(P / 'nonexistent-archive'))
  monkeypatch.setattr(C, 'failure_diagnosis', lambda archive: {})
  monkeypatch.setattr(C, 'maintenance_recent', lambda att: False)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  C.finish_exited_attempt(a, 49)
  assert C.STATE['attempt'] is a and C.STATE['phase'] == 'STOPPING_WORKERS' and C.STATE['failures_without_progress'] == 0
  # The next tick goes straight back to stopping, without a new observation or a relaunch.
  monkeypatch.setattr(C, 'observe', lambda att: pytest.fail('must not observe before the stops are confirmed'))
  C.observe_attempt(a, [node(OLD)], 'ACTIVE')
  assert 'attempt' not in C.STATE and C.STATE['phase'] == 'PENDING_RECOVERY' and C.STATE['failures_without_progress'] == 1


def test_stop_workers_treats_errors_as_unconfirmed(ctl, monkeypatch):
  outcomes = iter(['inactive', 'failed', 'active', 'unknown'])

  def run(cmd, **kw):
    return subprocess.CompletedProcess(cmd, 0, next(outcomes) + '\n', '')
  monkeypatch.setattr(C, 'ssh', lambda n, w: ['ssh'])
  monkeypatch.setattr(C, 'parallel', lambda fn, n: [fn(w) for w in range(4)])
  monkeypatch.setattr(C.subprocess, 'run', run)
  ok, res = C.stop_workers(C.STATE['attempt'])
  assert not ok and res == ['inactive', 'failed', 'active', 'unknown']
  monkeypatch.setattr(C, 'ssh', lambda n, w: (_ for _ in ()).throw(ValueError('missing host alias')))
  ok, res = C.stop_workers(C.STATE['attempt'])
  assert not ok and all(r.startswith('error: ') for r in res)


def test_data_order_guard_failure_becomes_a_blocker(ctl, monkeypatch, tmp_path):
  (tmp_path / 'worker-0.log').write_text('pt98k_runtime.DataOrderError: DATA_ORDER_GUARD: step 46 ...\n')
  monkeypatch.setattr(C, 'stop_workers', lambda att: (True, ['inactive'] * 8))
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: str(tmp_path))
  monkeypatch.setattr(C, 'failure_diagnosis', lambda archive: {'worker-0': ['pt98k_runtime.DataOrderError: DATA_ORDER_GUARD: step 46 ...']})
  monkeypatch.setattr(C, 'maintenance_recent', lambda att: False)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  C.finish_exited_attempt(C.STATE['attempt'], 45)
  assert C.STATE['phase'] == 'BLOCKED' and 'DATA_ORDER_GUARD' in C.STATE['blocked']['reason']
  monkeypatch.setattr(C, 'cloud', lambda: pytest.fail('a blocked run must not look for capacity'))
  assert C.tick() == 300 and C.STATE['phase'] == 'BLOCKED'


def test_paused_or_completed_lifecycle_holds_placement(ctl, monkeypatch):
  C.STATE.pop('attempt')
  monkeypatch.setattr(C, 'cloud', lambda: pytest.fail('a held run must not look for capacity'))
  for life in ('PAUSED', 'COMPLETED', 'ABANDONED'):
    monkeypatch.setattr(C, 'lifecycle', lambda life=life: life)
    assert C.tick() == 60 and C.STATE['phase'] == 'HELD' and life in C.STATE['reason']
  text = (P / 'controller.py').read_text()
  launch = text[text.index('def launch('):text.index('def tracking(')]
  assert "life=lifecycle()" in launch and "set_experiment_lifecycle(E,'ACTIVE'" not in launch   # rechecked before the claim


def test_restore_verification_uses_the_workers_record(ctl):
  a = C.STATE['attempt']
  a.update(restore_step_estimate=5, restore_actual=dict(run_id=a['claim']['run_id'], optimizer_step=10, rollout_synced=True))
  C.STATE['checkpoints'] = {}
  C.verify_restore(a, 11)
  assert C.STATE['checkpoints'].get('10', {}).get('restore_verified') and '5' not in C.STATE['checkpoints']


def test_worker_probe_reads_unit_state_and_restore_record(tmp_path):
  import re
  text = (P / 'controller.py').read_text()
  code = re.search(r'def observe\(a\):\n code="""(.*?)"""', text, re.S).group(1)
  job = 'job'
  audit = tmp_path / (job + '.worker-0.audit'); audit.mkdir()
  (audit / 'restore.json').write_text(json.dumps(dict(run_id='x', optimizer_step=45, rollout_synced=True)))
  (tmp_path / (job + '.worker-0.status.json')).write_text(json.dumps(dict(state='FAILED', exit_code=1)))
  q = dict(root=str(tmp_path), worker=0, job=job, unit='pt98k-test-no-such-unit-%d' % id(tmp_path))
  out = json.loads(subprocess.run(['python3', '-c', code], input=json.dumps(q), capture_output=True, text=True, check=True).stdout)
  assert out['restore']['optimizer_step'] == 45 and out['exited'] is True and out['active'] is False


def test_guard_marker_anywhere_in_the_log_or_audit_blocks(ctl, monkeypatch, tmp_path):
  log = tmp_path / 'worker-0.log'
  log.write_text('x\npt98k_runtime.DataOrderError: DATA_ORDER_GUARD: step 46 row 7 appears more than 8 times\n' +
                 ''.join('Error: shutdown noise %d\n' % i for i in range(20)))   # beyond the 6-line diagnosis window
  assert 'DATA_ORDER_GUARD' in C.blocker_in_logs(tmp_path)
  monkeypatch.setattr(C, 'stop_workers', lambda att: (True, ['inactive'] * 8))
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: str(tmp_path))
  monkeypatch.setattr(C, 'maintenance_recent', lambda att: False)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  C.finish_exited_attempt(C.STATE['attempt'], 45)
  assert C.STATE['phase'] == 'BLOCKED' and 'DATA_ORDER_GUARD' in C.STATE['blocked']['marker']


def test_guard_failure_sidecar_blocks_without_logs(ctl, monkeypatch, tmp_path):
  a = C.STATE['attempt']
  a['guard_failure'] = dict(message='DATA_ORDER_GUARD: step 2 ended incomplete', run_id=a['claim']['run_id'])
  monkeypatch.setattr(C, 'stop_workers', lambda att: (True, ['inactive'] * 8))
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: str(tmp_path / 'empty'))
  monkeypatch.setattr(C, 'maintenance_recent', lambda att: False)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  C.finish_exited_attempt(a, 1)
  assert C.STATE['phase'] == 'BLOCKED' and 'ended incomplete' in C.STATE['blocked']['marker']


def test_restore_below_the_committed_checkpoint_blocks(ctl, monkeypatch):
  a = C.STATE['attempt']
  a['restore_step_estimate'] = 45
  worker = dict(exited=False, active=True, restore=dict(run_id=a['claim']['run_id'], optimizer_step=0, rollout_synced=False),
                progress=None, status=None, ready=None, unit={}, tail='')
  monkeypatch.setattr(C, 'observe', lambda att: [dict(worker) for _ in range(8)])
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: 'archive')
  stops = []
  monkeypatch.setattr(C, 'stop_workers', lambda att: stops.append(1) or (True, ['inactive'] * 8))
  C.observe_attempt(a, [node(OLD)], 'ACTIVE')
  assert stops and C.STATE['phase'] == 'BLOCKED' and 'RESTORE_GUARD' in C.STATE['blocked']['reason'] and '45 steps' in C.STATE['blocked']['reason']


def test_describe_without_id_is_not_a_replacement(ctl, monkeypatch):
  describe_returns(monkeypatch, 0, json.dumps(dict(state='READY')))
  C.observe_attempt(C.STATE['attempt'], [], 'ACTIVE')
  assert 'attempt' in C.STATE and C.STATE['phase'] == 'OBSERVATION_UNAVAILABLE'


def exited_workers(a, exit_code, step):
  w = dict(exited=True, active=False, restore=None, guard_failure=None, ready=None, unit={'ActiveState': 'inactive'}, tail='',
           status=dict(state='FAILED' if exit_code else 'SUCCEEDED', exit_code=exit_code), progress=dict(optimizer_step=step))
  return [dict(w) for _ in range(8)]


def test_terminal_restore_completes_without_another_update(ctl, monkeypatch):
  a = C.STATE['attempt']
  a.update(restore_actual=dict(run_id=a['claim']['run_id'], optimizer_step=C.FINAL_STEP), restore_check=dict(result='ACCEPTED'),
           exit_seen=dict(at=0.0, workers=list(range(8))))
  workers = exited_workers(a, 0, C.FINAL_STEP)   # progress as restored (phase RESTORED), every worker exited 0
  for w in workers:
    w['restore'] = dict(run_id=a['claim']['run_id'], optimizer_step=C.FINAL_STEP)
  monkeypatch.setattr(C, 'observe', lambda att: workers)
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  monkeypatch.setattr(C, 'checkpoint_committed', lambda step, final=False, periods=None: step == C.FINAL_STEP)
  done = []
  monkeypatch.setattr(C, 'complete', lambda att: done.append(att) or C.retire(att, 'TRAINING_COMPLETE'))
  monkeypatch.setattr(C, 'finish_exited_attempt', lambda *a: pytest.fail('a terminal restore is a completion, not a failure'))
  C.observe_attempt(a, [node(OLD)], 'ACTIVE')
  assert done and C.STATE['phase'] == 'TRAINING_COMPLETE'


def test_restore_check_survives_a_controller_restart(ctl, monkeypatch):
  a = C.STATE['attempt']
  # Persisted by a controller that exited before deciding: the next observation must still validate it.
  a.update(restore_step_estimate=45, restore_actual=dict(run_id=a['claim']['run_id'], optimizer_step=0))
  live = exited_workers(a, None, 0)
  for w in live:
    w.update(exited=False, active=True, status=dict(state='RUNNING', exit_code=None))
  monkeypatch.setattr(C, 'observe', lambda att: live)
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: 'archive')
  monkeypatch.setattr(C, 'stop_workers', lambda att: (False, ['inactive'] * 7 + ['error: timed out']))
  C.observe_attempt(a, [node(OLD)], 'ACTIVE')
  assert C.STATE['blocked']['cleanup_pending'] and a['restore_check']['result'] == 'BLOCK' and C.STATE['phase'] == 'STOPPING_WORKERS'


def test_block_survives_infrastructure_loss(ctl, monkeypatch):
  a = C.STATE['attempt']
  C.set_blocked(a, 'RESTORE_GUARD: test')
  describe_returns(monkeypatch, 0, json.dumps(dict(id=NEW)))   # the instance is replaced before the stops were confirmed
  C.observe_attempt(a, [], 'ACTIVE')
  assert 'attempt' not in C.STATE and C.STATE['blocked']
  monkeypatch.setattr(C, 'cloud', lambda: pytest.fail('a blocked run must not be relaunched after infrastructure loss'))
  assert C.tick() == 300 and C.STATE['phase'] == 'BLOCKED'


def test_guard_failure_is_checked_before_maintenance(ctl, monkeypatch, tmp_path):
  a = C.STATE['attempt']
  a['guard_failure'] = dict(message='DATA_ORDER_GUARD: step 46 ...', run_id=a['claim']['run_id'])
  monkeypatch.setattr(C, 'stop_workers', lambda att: (True, ['inactive'] * 8))
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: str(tmp_path))
  monkeypatch.setattr(C, 'maintenance_recent', lambda att: True)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  C.finish_exited_attempt(a, 45)
  assert C.STATE['phase'] == 'BLOCKED'


def test_failed_log_collection_is_retried(ctl, monkeypatch, tmp_path):
  a = C.STATE['attempt']
  (tmp_path / 'worker-0.log').write_text('ARCHIVE FAILED rc=255\n')
  (tmp_path / 'worker-1.log').write_text('ordinary log\n')
  monkeypatch.setattr(C, 'stop_workers', lambda att: (True, ['inactive'] * 8))
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: str(tmp_path))
  monkeypatch.setattr(C, 'maintenance_recent', lambda att: False)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  C.finish_exited_attempt(a, 45)
  assert C.STATE['attempt'] is a and C.STATE['phase'] == 'COLLECTING_LOGS'
  C.finish_exited_attempt(a, 45)
  assert C.STATE['phase'] == 'COLLECTING_LOGS'
  C.finish_exited_attempt(a, 45)   # third try: go on with what there is
  assert 'attempt' not in C.STATE and C.STATE['phase'] == 'PENDING_RECOVERY'


def test_no_completion_while_a_peer_failed_or_still_runs(ctl, monkeypatch):
  monkeypatch.setattr(C, 'delete_checkpoint', lambda k, newest, keep: None)   # retention is not under test here
  a = C.STATE['attempt']
  a.update(restore_actual=dict(run_id=a['claim']['run_id'], optimizer_step=C.FINAL_STEP), restore_check=dict(result='ACCEPTED'))
  workers = exited_workers(a, 0, C.FINAL_STEP)
  for w in workers:
    w['restore'] = dict(run_id=a['claim']['run_id'], optimizer_step=C.FINAL_STEP)
  workers[3].update(exited=False, active=True, status=dict(state='RUNNING', exit_code=None))   # still finishing
  monkeypatch.setattr(C, 'observe', lambda att: workers)
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  monkeypatch.setattr(C, 'checkpoint_committed', lambda step, final=False, periods=None: True)
  monkeypatch.setattr(C, 'complete', lambda att: pytest.fail('must not complete while a peer runs'))
  monkeypatch.setattr(C, 'finish_exited_attempt', lambda *a: pytest.fail('a clean partial exit at the end is not a failure'))
  a['exit_seen'] = dict(at=0.0, workers=[i for i in range(8) if i != 3])
  monkeypatch.setattr(C.time, 'time', lambda: 100.0)
  C.observe_attempt(a, [node(OLD)], 'ACTIVE')
  assert C.STATE['phase'] == 'FINISHING'
  workers[3].update(exited=True, active=False, status=dict(state='FAILED', exit_code=1))   # the peer then fails
  a['exit_seen'] = dict(at=0.0, workers=list(range(8)))
  failed = []
  monkeypatch.setattr(C, 'finish_exited_attempt', lambda att, step: failed.append(step))
  C.observe_attempt(a, [node(OLD)], 'ACTIVE')
  assert failed


def test_guard_sidecar_blocks_at_detection(ctl, monkeypatch):
  a = C.STATE['attempt']
  live = exited_workers(a, None, 46)
  for w in live:
    w.update(exited=False, active=True, status=dict(state='RUNNING', exit_code=None))
  live[5]['guard_failure'] = dict(message='DATA_ORDER_GUARD: step 47 ...', run_id=a['claim']['run_id'])
  monkeypatch.setattr(C, 'observe', lambda att: live)
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  monkeypatch.setattr(C, 'stop_workers', lambda att: (False, ['error: timed out'] * 8))
  C.observe_attempt(a, [node(OLD)], 'ACTIVE')
  assert C.STATE['blocked']['cleanup_pending'] and C.STATE['phase'] == 'STOPPING_WORKERS'   # persisted before any stop


def test_block_waits_for_log_collection_and_keeps_good_copies(ctl, monkeypatch, tmp_path):
  a = C.STATE['attempt']
  C.set_blocked(a, 'RESTORE_GUARD: test')
  monkeypatch.setattr(C, 'stop_workers', lambda att: (True, ['inactive'] * 8))
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  monkeypatch.setattr(C, 'P', tmp_path)
  monkeypatch.setattr(C, 'nworkers', lambda n: 2)
  monkeypatch.setattr(C, 'parallel', lambda fn, n: [fn(w) for w in range(2)])
  copies = {0: ['good log 0'], 1: [None, 'good log 1']}   # worker 1 fails once

  def run(cmd, **kw):
    w = int(cmd[-1].split('.worker-')[1].split('.log')[0])
    text = copies[w].pop(0) if copies[w] else 'OVERWRITE'
    return subprocess.CompletedProcess(cmd, 0 if text else 255, text or '', '' if text else 'ssh failed')
  monkeypatch.setattr(C, 'ssh', lambda n, w: ['ssh'])
  monkeypatch.setattr(C.subprocess, 'run', run)
  C.block_attempt(a)
  assert C.STATE['attempt'] is a and C.STATE['phase'] == 'COLLECTING_LOGS'
  C.block_attempt(a)
  d = tmp_path / 'failures' / a['claim']['run_id'][:12]
  assert (d / 'worker-0.log').read_text() == 'good log 0' and (d / 'worker-1.log').read_text() == 'good log 1'
  assert 'attempt' not in C.STATE and C.STATE['phase'] == 'BLOCKED'


def committed(*steps, verified=()):
  return {str(k): dict(committed_seen_at=1.0, restore_verified=k in verified) for k in steps}


def test_retention_plan_matches_the_users_rule(ctl):
  C.STATE['checkpoints'] = committed(*range(5, 50, 5))
  delete, keep = C.retention_plan()
  assert delete == [5, 10, 15, 20, 25, 30, 35] and {40, 45} <= keep   # latest 2 kept (user 2026-10-25; was 3)
  C.STATE['checkpoints'] = committed(*range(5, 110, 5), verified=(20,))
  delete, keep = C.retention_plan()
  assert {50, 100, 105, 20, C.FINAL_STEP} <= keep and 50 not in delete and 100 not in delete and 20 not in delete
  assert delete == [k for k in range(5, 110, 5) if k not in (20, 50, 100, 105)]
  C.STATE['checkpoints'] = committed(5)
  assert C.retention_plan() == ([], {5})   # a single checkpoint is never deleted


def test_retention_keeps_restore_point_and_pins(ctl, monkeypatch):
  a = C.STATE['attempt']
  a.update(restore_step_estimate=25, restore_actual=dict(optimizer_step=25))
  monkeypatch.setitem(C.PLAN['durability']['retention'], 'pinned', [10])
  C.STATE['checkpoints'] = committed(*range(5, 50, 5))
  delete, keep = C.retention_plan(a)
  assert 25 in keep and 10 in keep and delete == [5, 15, 20, 30, 35]


def test_retention_caps_deletions_per_tick_and_honours_policy(ctl, monkeypatch):
  C.STATE['checkpoints'] = committed(*range(5, 50, 5))
  calls = []
  monkeypatch.setattr(C, 'delete_checkpoint', lambda k, newest, keep: calls.append((k, newest)))
  C.apply_retention(C.STATE['attempt'])
  assert calls == [(5, 45), (10, 45), (15, 45)]
  calls.clear()
  monkeypatch.setitem(C.PLAN['durability']['retention'], 'policy', 'KEEP_ALL')
  C.apply_retention(C.STATE['attempt'])
  assert calls == []


def test_delete_checkpoint_scope_guards(ctl, monkeypatch):
  monkeypatch.setattr(C, 'checkpoint_committed', lambda step, final=False, periods=None: pytest.fail('guards come first'))
  for bad in (0, 45, 50, '5'):
    with pytest.raises(RuntimeError, match='refusing'):
      C.delete_checkpoint(bad, 45, {35, 40, 45})
  with pytest.raises(RuntimeError, match='refusing'):
    C.delete_checkpoint(40, 45, {35, 40, 45})   # a kept checkpoint
  monkeypatch.setitem(C.PLAN, 'checkpoint_root', 'gs://rebecca_east5/other-experiment/' + C.PLAN['job_id'] + '/checkpoints/actor')
  with pytest.raises(RuntimeError, match='outside its scope'):
    C.delete_checkpoint(5, 45, {45})


class FakeBlob:
  def __init__(self, store, name, size=10):
    self.store, self.name, self.size = store, name, size

  def delete(self):
    self.store.log.append(('delete', self.name))
    self.store.names.discard(self.name)


class FakeStore:
  def __init__(self, names):
    self.names, self.log = set(names), []

  def bucket(self, name):
    assert name == 'rebecca_east5'
    return self

  def blob(self, name):
    return FakeBlob(self, name)

  def list_blobs(self, bucket, prefix, max_results=None):
    self.log.append(('list', prefix))
    found = sorted(n for n in self.names if n.startswith(prefix))
    return [FakeBlob(self, n) for n in found[:max_results]]

  def batch(self, raise_exception=False):
    import contextlib
    return contextlib.nullcontext()


def test_delete_checkpoint_order_and_log(ctl, monkeypatch, tmp_path):
  import google.cloud.storage as gcs
  prefix = C.PLAN['checkpoint_root'][len('gs://rebecca_east5/'):] + '/5/'
  store = FakeStore([prefix + '_CHECKPOINT_METADATA', prefix + 'model_params/a', prefix + 'optimizer_state/b',
                     prefix.replace('/5/', '/10/') + 'model_params/a'])
  monkeypatch.setattr(gcs, 'Client', lambda: store)
  monkeypatch.setattr(C, 'P', tmp_path)
  monkeypatch.setattr(C, 'checkpoint_committed', lambda step, final=False, periods=None: step == 45)
  C.STATE['checkpoints'] = committed(*range(5, 50, 5))
  C.delete_checkpoint(5, 45, {35, 40, 45})
  assert store.log[0] == ('delete', prefix + '_CHECKPOINT_METADATA')   # a partial delete never looks committed
  assert {n for op, n in store.log if op == 'list'} == {prefix} and not any(n.startswith(prefix) for n in store.names)
  assert any('/10/' in n for n in store.names)   # other checkpoints untouched
  rec = json.loads((tmp_path / 'checkpoint-deletions.jsonl').read_text())
  assert rec['step'] == 5 and rec['remaining_objects'] == 0 and C.STATE['checkpoints']['5']['deleted_at']
  monkeypatch.setattr(C, 'checkpoint_committed', lambda step, final=False, periods=None: False)   # the newer one vanished: delete nothing
  store.log.clear()
  C.delete_checkpoint(10, 45, {35, 40, 45})
  assert store.log == []


def v6(name, ident, state='READY'):
  return dict(name='projects/vision-mix/locations/us-east5-b/nodes/' + name, id=ident, state=state, health='HEALTHY',
              acceleratorType='v6e-32', networkEndpoints=[{}] * 8)


def set_members(members):
  p = json.loads(C.POOL_FILE.read_text())
  p['members'] = members
  C.POOL_FILE.write_text(json.dumps(p))


def test_candidates_prefer_layout_order_and_skip_disabled(ctl, monkeypatch):
  set_members(['v6a:0', 'v6b:0', 'v5p:0', 'gone:0'])
  names = {'v5p:0': NAME.split('/')[-1], 'v6a:0': 'rebecca-v6a', 'v6b:0': 'rebecca-v6b'}
  monkeypatch.setattr(C.DB, 'resource_observation_identity', lambda rid: {'tpu_name': names[rid]} if rid in names else None)
  monkeypatch.setattr(C.STORE, 'rows', lambda *a: [])
  for acc in ('v5p-64', 'v6e-32'):
    monkeypatch.setitem(C.layouts.LAYOUTS, acc, C.layouts.ALL_LAYOUTS[acc])
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'accelerators', ['v5p-64', 'v6e-32'])
  nodes = [v6('rebecca-v6b', 'b'), v6('rebecca-v6a', 'a', state='CREATING'), node(OLD)]
  assert [rid for rid, n in C.candidates(nodes)] == ['v5p:0', 'v6b:0']   # v5p-64 first; CREATING skipped
  C.STATE['disabled_layouts'] = {'v6e-32': dict(reason='x', run_id='r' * 12)}
  assert [rid for rid, n in C.candidates(nodes)] == ['v5p:0']
  assert C.resolve(v6('rebecca-v6b', 'b'))['env']['TPU_ZONE'] == 'us-east5-b'


def test_candidates_are_pool_members_without_a_pool_claim(ctl, monkeypatch):
  set_members(['v6a:0', 'v6b:0', 'v6c:0'])
  names = {'v6a:0': 'rebecca-v6a', 'v6b:0': 'rebecca-v6b', 'v6c:0': 'rebecca-v6c', 'outside:0': 'rebecca-v6d'}
  monkeypatch.setattr(C.DB, 'resource_observation_identity', lambda rid: {'tpu_name': names[rid]})
  sibling = json.loads(C.POOL_FILE.read_text())['runs']['C']['experiment']
  monkeypatch.setattr(C.STORE, 'rows', lambda *a: [dict(resource_id='v6a:0', state='RUNNING', experiment_id=sibling),       # a sibling trains there
                                                   dict(resource_id='v6b:0', state='RUNNING', experiment_id='someone-else'),  # stale: launch fences it
                                                   dict(resource_id='v6c:0', state='ABSENT', experiment_id=sibling)])
  monkeypatch.setitem(C.layouts.LAYOUTS, 'v6e-32', C.layouts.ALL_LAYOUTS['v6e-32'])
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'accelerators', ['v6e-32'])
  nodes = [v6('rebecca-v6a', 'a'), v6('rebecca-v6b', 'b'), v6('rebecca-v6c', 'c'), v6('rebecca-v6d', 'd')]   # v6d is not in the pool
  assert [rid for rid, n in C.candidates(nodes)] == ['v6b:0', 'v6c:0']


FREE = [('v5p64:0', 'v5p-64'), ('v6e32:0', 'v6e-32'), ('v6e32:1', 'v6e-32'), ('v5p32:0', 'v5p-32')]
ALL4 = ['v5p-64', 'v6e-64', 'v6e-32', 'v5p-32']


def waiting(**kw):
  return dict(dict(at=1000.0, waiting=True, placed=False, target=None, usable=ALL4), **kw)


def choices(intents, ready, now=1010.0, alive=('A', 'B', 'C')):
  return {r: C.pool_choice(r, ['A', 'B', 'C'], intents, ready, now, set(alive)) for r in intents if intents[r].get('waiting')}


def test_pool_priority_with_one_free_slice():
  intents = dict(A=waiting(), B=waiting(), C=waiting())
  assert choices(intents, FREE[1:2]) == dict(A='v6e32:0', B=None, C=None)


def test_pool_priority_with_two_free_slices():
  intents = dict(A=waiting(), B=waiting(), C=waiting())
  assert choices(intents, FREE[1:3]) == dict(A='v6e32:0', B=None, C=None)   # B waits until A is placed (a READY slot may be busy)
  assert choices(intents, FREE) == dict(A='v5p64:0', B=None, C=None)          # preference order: v5p-64 first
  intents['A'] = dict(at=1000.0, waiting=False, placed=True, target='v5p64:0')
  assert choices(intents, FREE[1:]) == dict(B='v6e32:0', C=None)               # then B, then C
  intents['B'] = dict(at=1000.0, waiting=False, placed=True, target='v6e32:0')
  assert choices(intents, FREE[2:]) == dict(C='v6e32:1')


def test_pool_targets_and_placements_free_lower_runs():
  intents = dict(A=waiting(target='v6e32:0'), B=waiting(), C=waiting())   # A is launching on its target: lower runs wait
  assert choices(intents, FREE[1:4]) == dict(A='v6e32:0', B=None, C=None)
  intents = dict(A=dict(at=1000.0, waiting=False, placed=True, target='busy:0'), B=waiting(), C=waiting())
  assert choices(intents, FREE[1:2]) == dict(B='v6e32:0', C=None)
  intents = dict(A=dict(at=1000.0, waiting=False), B=dict(at=1000.0, waiting=False), C=waiting())   # held/blocked/complete
  assert choices(intents, FREE[1:2]) == dict(C='v6e32:0')


def test_pool_ignores_stale_or_dead_higher_runs():
  intents = dict(A=waiting(at=0.0), B=waiting(at=1000.0), C=waiting(at=1000.0))
  assert choices(intents, FREE[1:2], now=C.POOL_FRESH + 1.0) == dict(A='v6e32:0', B='v6e32:0', C=None)   # A's record is stale: B goes
  intents = dict(A=waiting(), B=waiting(), C=waiting())
  assert choices(intents, FREE[1:2], alive=('B', 'C')) == dict(A='v6e32:0', B='v6e32:0', C=None)        # A's unit is stopped
  intents = dict(A=waiting(target='v6e32:0'), B=waiting())
  assert choices(intents, FREE[1:2], alive=('B',))['B'] == 'v6e32:0'   # a dead run's target binds nobody


def test_pool_respects_usable_layouts_and_skips():
  intents = dict(A=waiting(usable=['v5p-64', 'v6e-32']), B=waiting(), C=waiting())   # A cannot use the v5p-32
  assert choices(intents, [FREE[3]]) == dict(A=None, B='v5p32:0', C=None)
  intents = dict(A=waiting(skip=['v6e32:0']), B=waiting(), C=waiting())               # A's launch there just failed
  assert choices(intents, FREE[1:3]) == dict(A='v6e32:1', B=None, C=None)
  assert choices(intents, FREE[1:2]) == dict(A=None, B='v6e32:0', C=None)             # A cannot use the only free slot now


def test_pool_busy_listed_slot_cannot_invert_priority():
  # Codex pool review #1: X is READY but busy, Y idle. A (waiting, untargeted) would pick X first; B must not take Y.
  intents = dict(A=waiting(), B=waiting())
  assert choices(intents, [('X:0', 'v6e-32'), ('Y:0', 'v6e-32')]) == dict(A='X:0', B=None)
  intents['A'] = waiting(skip=['X:0'])                                                 # A's launch on X failed: A takes Y
  assert choices(intents, [('X:0', 'v6e-32'), ('Y:0', 'v6e-32')]) == dict(A='Y:0', B=None)


def tick_setup(monkeypatch, run, ready, states=None, succeed=False):
  """Make the next C.tick() act as run `run`'s controller (own STATE when `states` is given) seeing `ready` free slots."""
  monkeypatch.setattr(C, 'RUN', run)
  monkeypatch.setattr(C, 'E', json.loads(C.POOL_FILE.read_text())['runs'][run]['experiment'])
  if states is not None:
    monkeypatch.setattr(C, 'STATE', states.setdefault(run, dict(last_optimizer_step=0, history=[])))
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'accelerators', ALL4)
  monkeypatch.setattr(C, 'cloud', lambda: [n for _, n in ready])
  monkeypatch.setattr(C, 'candidates', lambda nodes: ready)
  monkeypatch.setattr(C.STORE, 'rows', lambda *a: [])
  monkeypatch.setattr(C, 'queue_gate', lambda: True)
  monkeypatch.setattr(C, 'status', REAL_STATUS)
  monkeypatch.setattr(C, 'retry_select', lambda *a: None)
  monkeypatch.setattr(C, 'observe_attempt', lambda a, nodes, life: 60)
  launched = []
  def launch(n, rid):
    launched.append(rid)
    if succeed:   # the claim succeeded: the run now trains on rid
      C.STATE['attempt'] = dict(resource_id=rid, node=n, claim=dict(run_id=run * 32))
  monkeypatch.setattr(C, 'launch', launch)
  if states is None:
    C.STATE.pop('attempt', None)
  return launched


def contention(monkeypatch, free, order):
  """Every run waits while the pool is full; then `free` slots open and the controllers tick in `order`."""
  states, got = {}, {}
  for run in ('C', 'B', 'A'):
    tick_setup(monkeypatch, run, [], states)
    C.tick()
    assert C.read_intents()[run]['waiting']
  for run in order:
    launched = tick_setup(monkeypatch, run, free, states, succeed=True)
    C.tick()
    got.setdefault(run, []).extend(launched)
  return states, got


def test_tick_contention_three_runs_two_free_slices(ctl, monkeypatch):
  free = [('v6e32:0', v6('rebecca-v6a', 'a')), ('v6e32:1', v6('rebecca-v6b', 'b'))]
  states, got = contention(monkeypatch, free, ('C', 'B', 'A', 'C', 'B', 'A'))   # lowest priority first: it must not take A's or B's
  assert got == dict(A=['v6e32:0'], B=['v6e32:1'], C=[])
  intents = C.read_intents()
  assert intents['A']['placed'] and intents['B']['placed'] and intents['C']['waiting'] and intents['C']['target'] is None
  assert states['C']['phase'] == 'PENDING_CAPACITY'


def test_tick_contention_three_runs_one_free_slice(ctl, monkeypatch):
  free = [('v6e32:0', v6('rebecca-v6a', 'a'))]
  states, got = contention(monkeypatch, free, ('B', 'C', 'A', 'B', 'C'))
  assert got == dict(A=['v6e32:0'], B=[], C=[])
  free = [('v6e32:1', v6('rebecca-v6b', 'b'))]   # another slice frees: B (next in priority) takes it, C still waits
  for run in ('C', 'B', 'C'):
    launched = tick_setup(monkeypatch, run, free, states, succeed=True)
    C.tick()
    got[run] += launched
  assert got == dict(A=['v6e32:0'], B=['v6e32:1'], C=[])


def test_lower_run_takes_a_slice_the_higher_runs_cannot_use(ctl, monkeypatch):
  free = [('v5p32:0', dict(v6('rebecca-v5p32', 'p'), acceleratorType='v5p-32'))]
  states = {}
  for run in ('C', 'B', 'A'):
    tick_setup(monkeypatch, run, [], states)
    if run != 'C':
      C.STATE['disabled_layouts'] = {'v5p-32': dict(reason='OOM', run_id='r' * 12)}   # A and B disabled the v5p-32 layout
    C.tick()
  got = tick_setup(monkeypatch, 'C', free, states, succeed=True)
  C.tick()
  assert got == ['v5p32:0']


def test_failed_launch_skips_the_slot_and_tries_the_next(ctl, monkeypatch):
  ready = [('v6e32:0', v6('rebecca-v6a', 'a')), ('v6e32:1', v6('rebecca-v6b', 'b'))]
  launched = tick_setup(monkeypatch, 'A', ready)
  C.tick()
  C.tick()
  assert launched == ['v6e32:0', 'v6e32:1'] and set(C.read_intents()['A']['skip']) == {'v6e32:0', 'v6e32:1'}


def test_held_blocked_and_complete_runs_are_not_waiting(ctl, monkeypatch):
  tick_setup(monkeypatch, 'A', [])
  monkeypatch.setattr(C, 'lifecycle', lambda: 'PAUSED')
  C.tick()
  assert C.read_intents()['A']['waiting'] is False and C.STATE['phase'] == 'HELD'
  C.STATE['blocked'] = dict(reason='x')
  C.tick()
  assert C.read_intents()['A']['waiting'] is False
  C.STATE.pop('blocked'); C.STATE['phase'] = 'TRAINING_COMPLETE'
  C.tick()
  assert C.read_intents()['A'] == dict(C.read_intents()['A'], waiting=False, placed=False, target=None)


def test_placed_run_publishes_its_slot(ctl, monkeypatch):
  monkeypatch.setattr(C, 'cloud', lambda: [])
  monkeypatch.setattr(C, 'observe_attempt', lambda a, nodes, life: 60)
  monkeypatch.setattr(C, 'retry_select', lambda *a: None)
  assert C.tick() == 60
  rec = C.read_intents()[C.RUN]
  assert rec['placed'] and rec['target'] == C.RID and rec['run_id'] == 'a' * 32


def test_launch_never_fences_a_sibling_runs_claim(ctl, monkeypatch):
  sibling = json.loads(C.POOL_FILE.read_text())['runs']['B']['experiment']
  rows = [dict(resource_id='v6e32:0', state='RUNNING', experiment_id=sibling, claim_token='t1', run_id='b' * 32),
          dict(resource_id='v6e32:0', state='RUNNING', experiment_id='someone-else', claim_token='t2', run_id='c' * 32)]
  fenced = []
  monkeypatch.setattr(C.STORE, 'rows', lambda *a: rows)
  monkeypatch.setattr(C.STORE, 'observe', lambda tok, state, detail=None: fenced.append(tok))
  monkeypatch.setattr(C, 'retry_permitted', lambda st, n: True)
  monkeypatch.setattr(C, 'reserved_elsewhere', lambda rid: False)
  monkeypatch.setattr(C, 'trust', lambda n: None)
  monkeypatch.setattr(C, 'idle', lambda n: [dict(idle=True)] * 8)
  monkeypatch.setattr(C, 'stage', lambda *a: pytest.fail('a slot with a sibling claim must not be staged'))
  C.STATE.pop('attempt')
  C.launch(v6('rebecca-v6a', 'a'), 'v6e32:0')
  assert fenced == ['t2'] and C.STATE['reason'] == 'Waiting for an active claim to close'


def test_reserved_elsewhere_allows_pool_siblings_only(ctl, monkeypatch):
  import io, staging_reservations
  runs = json.loads(C.POOL_FILE.read_text())['runs']
  snap = dict(resources=[dict(resource_id='r:0', tpu_name='rebecca-x', reservation=dict(experiment_id=runs['C']['experiment']))])
  monkeypatch.setattr(C.yaml, 'safe_load', lambda text: dict(experiments=[dict(id=runs['B']['experiment'], assigned_resource_ids=['r:0'])]))
  monkeypatch.setattr(C, 'default_registry_path', lambda db: type('P', (), {'read_text': lambda self: ''})())
  monkeypatch.setattr(staging_reservations, 'reservations', lambda: {'rebecca-x': runs['A']['experiment']})
  import urllib.request
  monkeypatch.setattr(urllib.request, 'urlopen', lambda url, timeout: io.StringIO(json.dumps(snap)))
  assert C.reserved_elsewhere('r:0') is False
  snap['resources'][0]['reservation']['experiment_id'] = 'gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-r2-20261019'
  assert C.reserved_elsewhere('r:0') is True and 'rlzero' in C.STATE['reason']


def test_unvalidated_layout_failure_before_first_step_disables_it(ctl, monkeypatch, tmp_path):
  a = C.STATE['attempt']
  a['node'] = v6('rebecca-v6b', 'b')
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'unvalidated_layouts', ['v6e-32'])
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'accelerators', ['v6e-32'])
  monkeypatch.setattr(C, 'stop_workers', lambda att: (True, ['inactive'] * 8))
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: str(tmp_path))
  monkeypatch.setattr(C, 'maintenance_recent', lambda att: False)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  (tmp_path / 'worker-0.log').write_text('GRPO_PHASE=STARTING_PRODUCTION\nRESOURCE_EXHAUSTED: Out of memory while trying to allocate\n')
  monkeypatch.setattr(C, 'status', REAL_STATUS)   # the real status(): its cleanup must not erase the disable record
  C.finish_exited_attempt(a, 0)
  assert 'v6e-32' in C.STATE['disabled_layouts'] and C.STATE['phase'] == 'PENDING_RECOVERY'
  monkeypatch.setattr(C, 'cloud', lambda: pytest.fail('a run with every layout disabled must not look for capacity'))
  for _ in range(2):   # it survives later status updates and ticks
    assert C.tick() == 300 and C.STATE['phase'] == 'BLOCKED' and 'v6e-32' in C.STATE['reason'] and 'v6e-32' in C.STATE['disabled_layouts']


def test_setup_failure_does_not_disable_a_layout(ctl, monkeypatch, tmp_path):
  a = C.STATE['attempt']
  a['node'] = v6('rebecca-v6b', 'b')
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'unvalidated_layouts', ['v6e-32'])
  monkeypatch.setattr(C, 'stop_workers', lambda att: (True, ['inactive'] * 8))
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: str(tmp_path))
  monkeypatch.setattr(C, 'maintenance_recent', lambda att: False)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  (tmp_path / 'worker-0.log').write_text('GRPO_PHASE=STAGING_RUNTIME\nerror: Failed to download distribution\n')
  monkeypatch.setattr(C, 'status', REAL_STATUS)
  C.finish_exited_attempt(a, 0)
  assert not C.STATE.get('disabled_layouts') and C.STATE['phase'] == 'PENDING_RECOVERY'


def test_pending_status_keeps_persistent_records(ctl, monkeypatch):
  C.STATE.update(disabled_layouts={'v6e-32': dict(reason='x', run_id='r' * 12)}, validated_layouts={'v5p-64': {}}, hardware_log=[{}],
                 checkpoints={'5': {}}, blocked=None)
  monkeypatch.setattr(C, 'status', REAL_STATUS)
  C.status('PENDING_CAPACITY', compatible_ready=0, ready=[], layouts_off=['v6e-32'])
  C.status('TRAINING', optimizer_step=1)
  assert C.STATE['disabled_layouts'] and C.STATE['validated_layouts'] and C.STATE['hardware_log'] and C.STATE['checkpoints']


def test_progress_validates_layout_and_logs_hardware(ctl, monkeypatch):
  a = C.STATE['attempt']
  a.update(node=v6('rebecca-v6b', 'b'), restore_actual=dict(run_id=a['claim']['run_id'], optimizer_step=45), restore_check=dict(result='ACCEPTED'))
  C.STATE['hardware_log'] = [dict(run_id=a['claim']['run_id'], accelerator='v6e-32')]
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'unvalidated_layouts', ['v6e-32'])
  live = [dict(exited=False, active=True, restore=None, guard_failure=None, ready=None, unit={}, tail='', status=dict(exit_code=None),
               progress=dict(optimizer_step=46), hbm=dict(peak_gib=27.5, limit_gib=31.25)) for _ in range(8)]
  monkeypatch.setattr(C, 'observe', lambda att: live)
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  monkeypatch.setattr(C, 'note_checkpoints', lambda step, att=None: None)
  monkeypatch.setattr(C, 'verify_wandb', lambda: None)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  C.observe_attempt(a, [v6('rebecca-v6b', 'b')], 'ACTIVE')
  assert C.STATE['validated_layouts']['v6e-32']['hbm_peak_gib'] == 27.5 and a['progressed']
  assert C.STATE['hardware_log'][0]['first_new_step'] == 46 and C.STATE['phase'] == 'TRAINING'   # restored + 1


def guard_case(ctl, monkeypatch, tmp_path, log, **attempt):
  a = C.STATE['attempt']
  a.update(node=v6('rebecca-v6b', 'b'), **attempt)
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'unvalidated_layouts', ['v6e-32'])
  monkeypatch.setattr(C, 'stop_workers', lambda att: (True, ['inactive'] * 8))
  monkeypatch.setattr(C, 'archive_worker_logs', lambda att: str(tmp_path))
  monkeypatch.setattr(C, 'maintenance_recent', lambda att: False)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  monkeypatch.setattr(C, 'status', REAL_STATUS)
  (tmp_path / 'worker-0.log').write_text(log)
  for _ in range(C.ARCHIVE_TRIES):   # a failed log copy is retried before the outcome is recorded
    C.finish_exited_attempt(a, 0)
    if 'attempt' not in C.STATE:
      break
  return C.STATE['failure_log'][-1]['layout_guard']


def test_unhealthy_node_does_not_disable_the_layout(ctl, monkeypatch, tmp_path):
  decision = guard_case(ctl, monkeypatch, tmp_path, 'GRPO_PHASE=STARTING_PRODUCTION\nRuntimeError: TPU halted\n', health_at_exit='UNHEALTHY_TPU')
  assert decision.startswith('node health UNHEALTHY_TPU') and not C.STATE.get('disabled_layouts')


def test_restore_record_proves_production_when_logs_are_lost(ctl, monkeypatch, tmp_path):
  decision = guard_case(ctl, monkeypatch, tmp_path, 'ARCHIVE FAILED rc=255\n',
                        restore_actual=dict(run_id='a' * 32, optimizer_step=45))
  assert decision == 'disable' and 'v6e-32' in C.STATE['disabled_layouts']


def test_sibling_validation_counts(ctl, monkeypatch, tmp_path):
  sib = tmp_path / 'sibling'; sib.mkdir()
  (sib / 'controller-state.json').write_text(json.dumps(dict(validated_layouts={'v6e-32': dict(optimizer_step=2, fingerprint=C.layout_fingerprint('v6e-32'))})))
  monkeypatch.setitem(C.PLAN, 'siblings', [str(sib)])
  decision = guard_case(ctl, monkeypatch, tmp_path, 'GRPO_PHASE=STARTING_PRODUCTION\nRESOURCE_EXHAUSTED\n')
  assert decision.startswith('validated') and not C.STATE.get('disabled_layouts')


def test_sibling_validation_of_another_configuration_does_not_count(ctl, monkeypatch, tmp_path):
  sib = tmp_path / 'sibling'; sib.mkdir()
  (sib / 'controller-state.json').write_text(json.dumps(dict(validated_layouts={'v6e-32': dict(optimizer_step=2, fingerprint='0' * 16)})))
  monkeypatch.setitem(C.PLAN, 'siblings', [str(sib)])
  decision = guard_case(ctl, monkeypatch, tmp_path, 'GRPO_PHASE=STARTING_PRODUCTION\nRESOURCE_EXHAUSTED\n')
  assert decision == 'disable' and 'v6e-32' in C.STATE['disabled_layouts']


def test_unhealthy_evidence_survives_a_healthy_reading(ctl, monkeypatch, tmp_path):
  a = C.STATE['attempt']
  a['node'] = v6('rebecca-v6b', 'b')
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'unvalidated_layouts', ['v6e-32'])
  w = dict(exited=False, active=True, restore=None, guard_failure=None, ready=None, unit={}, tail='', status=dict(exit_code=None), progress=None)
  workers = [dict(w) for _ in range(8)]
  workers[0].update(exited=True, active=False, status=dict(exit_code=1))
  monkeypatch.setattr(C, 'observe', lambda att: workers)
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  sick = v6('rebecca-v6b', 'b'); sick['health'] = 'UNHEALTHY_TPU'
  C.observe_attempt(a, [sick], 'ACTIVE')                       # one worker exits while the node is unhealthy
  for wk in workers:
    wk.update(exited=True, active=False, status=dict(exit_code=1))
  C.observe_attempt(a, [v6('rebecca-v6b', 'b')], 'ACTIVE')     # peers exit after health is back: a new exit set
  assert a['unhealthy_at_exit'] == 'UNHEALTHY_TPU' and a['health_at_exit'] == 'HEALTHY'
  decision = guard_case(ctl, monkeypatch, tmp_path, 'GRPO_PHASE=STARTING_PRODUCTION\nRuntimeError: TPU halted\n')
  assert decision.startswith('node health UNHEALTHY_TPU') and not C.STATE.get('disabled_layouts')


def test_exit_on_an_unhealthy_node_is_confirmed_then_finished(ctl, monkeypatch):
  a = C.STATE['attempt']
  a['node'] = v6('rebecca-v6b', 'b')
  w = dict(exited=True, active=False, restore=None, guard_failure=None, ready=None, unit={}, tail='', status=dict(exit_code=1), progress=None)
  workers = [dict(w) for _ in range(8)]
  monkeypatch.setattr(C, 'observe', lambda att: workers)
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  monkeypatch.setattr(C, 'status', REAL_STATUS)
  finished = []
  monkeypatch.setattr(C, 'finish_exited_attempt', lambda att, step: finished.append(step))
  sick = v6('rebecca-v6b', 'b'); sick['health'] = 'UNHEALTHY_TPU'
  now = [1000.0]
  monkeypatch.setattr(C.time, 'time', lambda: now[0])
  C.observe_attempt(a, [sick], 'ACTIVE')
  assert C.STATE['phase'] == 'CONFIRMING_EXIT' and a['unhealthy_at_exit'] == 'UNHEALTHY_TPU' and not finished
  now[0] += 45
  C.observe_attempt(a, [sick], 'ACTIVE')   # still unhealthy: recovery must proceed, not stall
  assert finished


def test_changed_layout_is_revalidated(ctl, monkeypatch):
  a = C.STATE['attempt']
  a.update(node=v6('rebecca-v6b', 'b'), restore_actual=dict(run_id=a['claim']['run_id'], optimizer_step=0), restore_check=dict(result='ACCEPTED'))
  monkeypatch.setitem(C.PLAN['capacity_policy'], 'unvalidated_layouts', ['v6e-32'])
  C.STATE['validated_layouts'] = {'v6e-32': dict(fingerprint='old0000000000000', optimizer_step=3)}
  live = [dict(exited=False, active=True, restore=None, guard_failure=None, ready=None, unit={}, tail='', status=dict(exit_code=None),
               progress=dict(optimizer_step=1), hbm=dict(peak_gib=20.0, limit_gib=31.25)) for _ in range(8)]
  monkeypatch.setattr(C, 'observe', lambda att: live)
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  monkeypatch.setattr(C, 'note_checkpoints', lambda step, att=None: None)
  monkeypatch.setattr(C, 'verify_wandb', lambda: None)
  monkeypatch.setattr(C.STORE, 'observe', lambda *a, **k: None)
  C.observe_attempt(a, [v6('rebecca-v6b', 'b')], 'ACTIVE')
  assert C.STATE['validated_layouts']['v6e-32']['fingerprint'] == C.layout_fingerprint('v6e-32') and C.layout_validated('v6e-32')


def test_sibling_disable_of_the_same_configuration_is_shared(ctl, monkeypatch, tmp_path):
  sib = tmp_path / 'sib'; sib.mkdir()
  rec = dict(reason='unvalidated v6e-64 layout failed before its first optimizer step', run_id='s' * 32, fingerprint=C.layout_fingerprint('v6e-64'))
  (sib / 'controller-state.json').write_text(json.dumps(dict(disabled_layouts={'v6e-64': rec, 'v5p-32': dict(rec, fingerprint='0' * 16)})))
  monkeypatch.setitem(C.PLAN, 'siblings', [str(sib)])
  off = C.layouts_disabled()
  assert off['v6e-64']['source'] == 'sib' and 'v5p-32' not in off   # another configuration's failure is not shared
  C.STATE['validated_layouts'] = {'v6e-64': dict(fingerprint=C.layout_fingerprint('v6e-64'))}
  assert 'v6e-64' not in C.layouts_disabled()   # a validation anywhere outweighs a sibling's pre-step failure
  C.STATE['validated_layouts'] = {}
  C.STATE['disabled_layouts'] = {'v6e-64': rec}   # this run's own disable is lifted once a sibling validates the same layout
  (sib / 'controller-state.json').write_text(json.dumps(dict(validated_layouts={'v6e-64': dict(optimizer_step=1, fingerprint=rec['fingerprint'])})))
  assert 'v6e-64' not in C.layouts_disabled() and 'v6e-64' in C.STATE['disabled_layouts']


def test_only_stopped_units_are_dead(monkeypatch):
  states = dict(A='inactive', B='activating', C='', SFT='active')   # C: systemctl could not be read
  units = {x['unit']: r for r, x in C.pool()['runs'].items()}
  monkeypatch.setattr(C.subprocess, 'run', lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, states[units[cmd[-1]]] + '\n', ''))
  assert REAL_UNITS_ALIVE() == {'B', 'C', 'SFT'}


def test_orphan_claim_without_an_attempt_is_closed(ctl, monkeypatch):
  closed = []
  rows = [dict(resource_id='v6e32:0', state='LAUNCHING', experiment_id=C.E, claim_token='orphan', run_id='o' * 32),
          dict(resource_id='v6e32:1', state='RUNNING', experiment_id=C.E, claim_token='old', run_id='h' * 32),
          dict(resource_id='v6e32:2', state='LOST', experiment_id=C.E, claim_token='done', run_id='d' * 32)]
  launched = tick_setup(monkeypatch, C.RUN, [])
  monkeypatch.setattr(C.STORE, 'rows', lambda *a: rows)
  monkeypatch.setattr(C.STORE, 'observe', lambda tok, state, detail=None: closed.append((tok, detail[:20])))
  C.STATE['history'] = [dict(claim=dict(run_id='h' * 32))]
  C.tick()
  assert [t for t, _ in closed] == ['orphan', 'old'] and closed[0][1].startswith('Orphan claim') and launched == []


def test_restore_guard_code_crash_does_not_disable_the_layout(ctl, monkeypatch, tmp_path):
  log = ('GRPO_PHASE=STARTING_PRODUCTION\nFatal Python error: Aborted\n'
         '  File "/x/pt98k_runtime.py", line 114 in sync_restored_policy\n'
         '  File "/x/gemma_production_entry_20260919.py", line 340 in restored_policy\n')
  decision = guard_case(ctl, monkeypatch, tmp_path, log)
  assert decision.startswith('restore-guard code failure') and not C.STATE.get('disabled_layouts')
  assert C.STATE['phase'] == 'PENDING_RECOVERY'


def test_worker_probe_flags_a_dead_child_behind_a_live_wrapper(ctl, monkeypatch, tmp_path):
  """2026-10-22 run B: the training process aborted, the wrapper kept waiting for EOF and the unit stayed active."""
  import os, sys
  fake = tmp_path / 'bin'; fake.mkdir()
  (fake / 'systemctl').write_text('#!/bin/sh\necho ActiveState=active\necho SubState=running\necho Result=success\necho ExecMainStatus=0\n')
  (fake / 'systemctl').chmod(0o755)
  job = C.PLAN['job_id']
  dead = subprocess.Popen(['true']); dead.wait()   # a reaped pid: /proc/<pid> is gone
  def probe(child_pid):
    (tmp_path / (job + '.worker-0.status.json')).write_text(json.dumps(dict(state='RUNNING', child_pid=child_pid, exit_code=None)))
    got = {}
    def remote(n, w, code, payload, timeout=None):
      p = subprocess.run([sys.executable, '-c', code], input=json.dumps(payload), capture_output=True, text=True,
                         env=dict(os.environ, PATH=str(fake) + ':' + os.environ['PATH']))
      assert p.returncode == 0, p.stderr
      got[w] = json.loads(p.stdout)
      return got[w]
    monkeypatch.setattr(C, 'remote', remote)
    monkeypatch.setattr(C, 'parallel', lambda fn, n: [fn(0)])
    monkeypatch.setattr(C, 'P', tmp_path)
    return C.observe(C.STATE['attempt'])[0]
  out = probe(dead.pid)
  assert out['child_dead'] and out['exited'] and not out['active']
  out = probe(os.getpid())   # a live child: still running
  assert not out['child_dead'] and not out['exited'] and out['active']


def cache_files(d, name):
  d.mkdir()
  for f in ['a.py', 'layouts.py']:
    (d / f).write_text('same code ' + f)
  (d / 'gemma_x.py').write_text('patch')
  (d / 'prepare_and_run.sh').write_text('adapter=/home/rebecca/grpo-gsm8k-20260912/' + name + '\n')
  return d


def test_compile_cache_key_is_shared_by_runs_and_tracks_code_and_layout(ctl, monkeypatch, tmp_path):
  monkeypatch.setattr(C, 'CACHE_CODE', ['a.py', 'layouts.py'])
  keys = {}
  for name in ('runA', 'runB'):
    monkeypatch.setattr(C, 'P', cache_files(tmp_path / name, name))
    keys[name] = C.compile_cache_key('v6e-32')
  assert keys['runA'] == keys['runB'] and C.compile_cache_key('v5p-64') != keys['runB']
  (tmp_path / 'runB' / 'gemma_x.py').write_text('patched differently')
  assert C.compile_cache_key('v6e-32') != keys['runA']


class CacheBlob:
  def __init__(self, name, gen=5, sha='s' * 64):
    self.name, self.generation, self.size, self.metadata = name, gen, 123, dict(sha256=sha)


def test_compile_cache_choice_prefers_own_then_sibling_and_skips_bad(ctl, monkeypatch):
  monkeypatch.setattr(C, 'compile_cache_key', lambda acc: 'k1')
  present = {}
  monkeypatch.setattr(C, 'cache_bucket', lambda: type('B', (), {'get_blob': lambda self, n: present.get(n)})())
  assert C.compile_cache_choice('v6e-32') is None   # cold
  sib = [r for r in ('A', 'B', 'C') if r != C.RUN][0]
  present[C.CACHE_PREFIX + 'k1/' + sib + '.tar'] = CacheBlob(C.CACHE_PREFIX + 'k1/' + sib + '.tar')
  got = C.compile_cache_choice('v6e-32')
  assert got['source'] == sib and got['generation'] == 5 and got['uri'] == 'gs://rebecca_east5/' + C.CACHE_PREFIX + 'k1/' + sib + '.tar'
  present[C.CACHE_PREFIX + 'k1/' + C.RUN + '.tar'] = CacheBlob(C.CACHE_PREFIX + 'k1/' + C.RUN + '.tar', gen=9)
  assert C.compile_cache_choice('v6e-32')['source'] == C.RUN
  C.STATE['compile_cache_bad'] = {'k1': {}}
  assert C.compile_cache_choice('v6e-32') is None
  C.STATE['compile_cache_bad'] = {}
  monkeypatch.setattr(C, 'cache_bucket', lambda: (_ for _ in ()).throw(RuntimeError('no gcs')))
  assert C.compile_cache_choice('v6e-32') is None and 'no gcs' in C.STATE['compile_cache_error']['error']


def test_publish_runs_once_from_the_process0_host(ctl, monkeypatch):
  present = {}
  monkeypatch.setattr(C, 'cache_bucket', lambda: type('B', (), {'get_blob': lambda self, n: present.get(n)})())
  counts = [40, 40, 40, 40, 40, 40, 57, 40]   # JAX process 0 ran on cloud worker 6 (as in r3): its directory grew
  calls = []
  def remote(n, w, code, data, timeout=45):
    if 'count' in code:
      return dict(n=counts[w])
    calls.append((w, data))
    return dict(result='PUBLISHED')
  monkeypatch.setattr(C, 'remote', remote)
  monkeypatch.setattr(C, 'parallel', lambda fn, n: [fn(w) for w in range(8)])
  monkeypatch.setattr(C, 'publish_compile_cache', REAL_PUBLISH)
  a = dict(C.STATE['attempt'], compile_cache_key='k-launch')
  monkeypatch.setattr(C, 'compile_cache_key', lambda acc: pytest.fail('the key fixed at launch must be used'))
  out = C.publish_compile_cache(a)
  assert out['result'] == 'PUBLISHED' and out['worker'] == 6 and calls == [(6, dict(script=str(C.P / 'compile_cache.py'), run_id=a['claim']['run_id'], key='k-launch', run=C.RUN))]
  counts[:] = [40] * 8   # nothing new anywhere (restored from this run's own object)
  assert C.publish_compile_cache(a)['result'] == 'NO_NEW_ENTRIES' and len(calls) == 1
  present[C.CACHE_PREFIX + 'k-launch/' + C.RUN + '.tar'] = CacheBlob('x')
  assert C.publish_compile_cache(a)['result'] == 'EXISTS' and len(calls) == 1


def test_cache_io_failure_marks_the_key_bad_only_on_repeat(ctl, monkeypatch, tmp_path):
  for n, expect_bad in ((1, False), (2, True)):
    C.STATE['attempt'] = dict(node=node(OLD), resource_id=C.RID, claim=dict(run_id=str(n) * 32, claim_token='tok'), started_at=0.0,
                              compile_cache=dict(key='k1', source='B'))
    d = tmp_path / str(n); d.mkdir()
    guard_case(ctl, monkeypatch, d, 'GRPO_COMPILE_CACHE_FAILED {"kind": "io", "error": "503"}\n')
    assert ('k1' in (C.STATE.get('compile_cache_bad') or {})) is expect_bad


def test_cache_restore_failure_is_setup_not_layout_and_marks_the_key_bad(ctl, monkeypatch, tmp_path):
  C.STATE['attempt']['compile_cache'] = dict(key='k1', source='B')
  decision = guard_case(ctl, monkeypatch, tmp_path, 'GRPO_COMPILE_CACHE_FAILED {"error": "artifact mismatch"}\n')
  assert decision.startswith('compile cache restore failed') and not C.STATE.get('disabled_layouts')
  assert 'k1' in C.STATE['compile_cache_bad']



def test_cache_publish_waits_for_two_steps_runs_off_tick_and_retries(ctl, monkeypatch):
  import concurrent.futures
  results = [dict(result='ERROR'), dict(result='PUBLISHED')]
  started = []
  class Sync:
    def submit(self, fn, a):
      f = concurrent.futures.Future(); started.append(a['claim']['run_id']); f.set_result(results.pop(0)); return f
  monkeypatch.setattr(C, 'PUBLISHER', Sync()); monkeypatch.setattr(C, 'PUBLISHING', {})
  now = [1000.0]
  monkeypatch.setattr(C.time, 'time', lambda: now[0])
  a = C.STATE['attempt']
  C.maybe_publish_cache(a, 46, 45)
  assert not started   # one new step: step-1 executables may still be younger than the quiet window
  C.maybe_publish_cache(a, 47, 45); C.maybe_publish_cache(a, 47, 45)
  assert started == [a['claim']['run_id']] and a['compile_cache_publish']['result'] == 'ERROR' and a['compile_cache_publish']['tries'] == 1
  C.maybe_publish_cache(a, 48, 45)
  assert len(started) == 1   # spaced 10 min apart
  now[0] += C.CACHE_PUBLISH_SPACING
  C.maybe_publish_cache(a, 49, 45); C.maybe_publish_cache(a, 49, 45)
  assert a['compile_cache_publish']['result'] == 'PUBLISHED' and len(started) == 2
  now[0] += 10 * C.CACHE_PUBLISH_SPACING
  C.maybe_publish_cache(a, 60, 45)
  assert len(started) == 2   # published: never again


def test_a_changed_layout_lifts_its_own_disable(ctl):
  """2026-10-22: v6e-32 failed at 8192 and was then changed (offload_optimizer_for_accumulate): the disable covered the
  configuration that failed, so the new one is unvalidated and guarded again. A matching or fingerprint-less disable stays."""
  C.STATE['disabled_layouts'] = {'v6e-32': dict(reason='OOM', run_id='r' * 32, fingerprint='0' * 16),
                                 'v6e-64': dict(reason='OOM', run_id='r' * 32, fingerprint=C.layout_fingerprint('v6e-64')),
                                 'v5p-32': dict(reason='old record', run_id='r' * 32)}
  off = C.layouts_disabled()
  assert 'v6e-32' not in off and 'v6e-64' in off and 'v5p-32' in off



def test_legacy_cadence_checkpoints_stay_visible(ctl, monkeypatch):
  """2026-10-22: B moved from every 5 steps to every 2; its committed 25/35 must still count."""
  monkeypatch.setattr(C, 'PERIOD', 2)
  C.STATE['checkpoints'] = {'25': dict(committed_seen_at=1.0), '30': dict(committed_seen_at=1.0), '35': dict(committed_seen_at=1.0)}
  C.STATE['last_optimizer_step'] = 36
  reads = []
  def committed(step, final=False, periods=None):
    reads.append(step)
    return step in (25, 30, 35)
  monkeypatch.setattr(C, 'checkpoint_committed', committed)
  assert C.restore_baseline() == 35 and reads == [36, 35]   # newest candidate first (on-cadence 36 is not committed)
  monkeypatch.undo()


def test_off_period_metadata_reads_only_for_known_checkpoints(ctl, monkeypatch):
  monkeypatch.setattr(C, 'PERIOD', 2)
  C.STATE['checkpoints'] = {'35': dict(committed_seen_at=1.0)}
  monkeypatch.setitem(sys.modules, 'google.cloud.storage', None)   # any read raises -> False, never a crash
  assert C.checkpoint_committed(37) is False   # unknown odd step: no read at all


def test_cadence_does_not_change_the_compile_cache_key(ctl, monkeypatch, tmp_path):
  monkeypatch.setattr(C, 'CACHE_CODE', ['a.py', 'layouts.py'])
  monkeypatch.setattr(C, 'P', cache_files(tmp_path / 'runA', 'runA'))
  base = C.compile_cache_key('v6e-32')
  cmd = [a.replace('checkpoint_period=5', 'checkpoint_period=1') for a in C.PLAN['command']]
  monkeypatch.setitem(C.PLAN, 'command', cmd)
  assert C.compile_cache_key('v6e-32') == base


def relaunch_setup(ctl, monkeypatch, tmp_path, newest):
  monkeypatch.setattr(C, 'RELAUNCH_REQUEST', tmp_path / 'relaunch-request.json')
  monkeypatch.setattr(C, 'P', tmp_path)
  (tmp_path / 'relaunch-request.json').write_text(json.dumps(dict(after_step=65, reason='per-run cadence', approval='user 2026-10-22')))
  C.STATE['checkpoints'] = {str(k): dict(committed_seen_at=1.0) for k in (55, 60, newest)}
  monkeypatch.setattr(C, 'checkpoint_committed', lambda k, final=False, periods=None: True)
  stops = []
  monkeypatch.setattr(C, 'stop_workers', lambda a, deadline=None: stops.append(deadline) or (True, ['inactive'] * 8))
  observed = []
  monkeypatch.setattr(C.STORE, 'observe', lambda tok, state, detail=None: observed.append((state, detail)))
  monkeypatch.setattr(C, 'status', REAL_STATUS)
  monkeypatch.setattr(C, 'observe', lambda a: [wk(newest, newest * ACC)] * 8)   # fresh boundary at dispatch
  monkeypatch.setattr(C, 'verified_unfrozen', lambda a: True)
  return stops, observed


def wk(step, micro, active=True, age=30.0, phase='TRAINING'):
  return dict(active=active, exited=not active, progress=dict(phase=phase, optimizer_step=step, microbatch=micro, observed_at=C.time.time() - age))


ACC = 8   # v5p-64 layout (micro 4): 8 microbatches per optimizer step


def test_planned_relaunch_needs_the_exact_boundary_on_every_worker(ctl, monkeypatch, tmp_path):
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 60)
  a = C.STATE['attempt']
  assert C.attempt_accumulation(a) == ACC
  assert C.planned_relaunch(a, [wk(61, 61 * ACC)] * 8) is False and not stops                    # 65 not committed yet
  C.STATE['checkpoints']['65'] = dict(committed_seen_at=2.0)
  assert C.planned_relaunch(a, [wk(65, 65 * ACC)] * 7 + [wk(65, 65 * ACC + 1)]) is False and not stops   # one microbatch of 66 done
  assert C.planned_relaunch(a, [wk(66, 66 * ACC)] * 8) is False and not stops                    # step 66 completed, uncommitted
  assert (tmp_path / 'relaunch-request.json').exists() and 'planned_relaunch' not in a


def test_planned_relaunch_releases_without_a_failure(ctl, monkeypatch, tmp_path):
  stops, observed = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  before = C.STATE['failures_without_progress']
  rid = C.STATE['attempt']['resource_id']
  assert C.planned_relaunch(C.STATE['attempt'], [wk(65, 65 * ACC)] * 8) is True
  assert stops and 'attempt' not in C.STATE and C.STATE['phase'] == 'PENDING_RECOVERY' and 'not a failure' in C.STATE['reason']
  assert C.STATE['failures_without_progress'] == before and ctl['absent'] and 'PLANNED_RELAUNCH' in ctl['absent'][-1]
  assert C.STATE['prefer_rid']['rid'] == rid and C.STATE['planned_relaunches'][-1]['checkpoint'] == 65
  assert not (tmp_path / 'relaunch-request.json').exists() and list(tmp_path.glob('relaunch-request.done-*.json'))


def test_unconfirmed_planned_stop_resumes_as_planned_not_as_a_failure(ctl, monkeypatch, tmp_path):
  stops, observed = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  results = [(False, ['active'] + ['inactive'] * 7), (True, ['inactive'] * 8)]
  monkeypatch.setattr(C, 'stop_workers', lambda a, deadline=None: results.pop(0))
  monkeypatch.setattr(C, 'finish_exited_attempt', lambda a, step: pytest.fail('a planned stop must not take the failure path'))
  monkeypatch.setattr(C, 'observe', lambda a: [wk(65, 65 * ACC)] + [wk(65, 65 * ACC, active=False)] * 7)   # partly stopped
  a = C.STATE['attempt']
  assert C.planned_relaunch(a, [wk(65, 65 * ACC)] * 8) is True and C.STATE['phase'] == 'STOPPING_WORKERS'
  describe_returns(monkeypatch, 0, json.dumps(dict(id=OLD, state='READY')))
  C.observe_attempt(a, [node(OLD)], 'ACTIVE')   # next tick: resumes its own cleanup
  assert 'attempt' not in C.STATE and 'not a failure' in C.STATE['reason'] and C.STATE['failures_without_progress'] == 0


def test_undelivered_planned_stop_is_withdrawn_once_training_moves_on(ctl, monkeypatch, tmp_path):
  """Codex round 2 #2: no stop landed, training continued past the boundary: never kill the uncommitted step."""
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  monkeypatch.setattr(C, 'stop_workers', lambda a, deadline=None: stops.append(1) or (False, ['error: ssh'] * 8))
  a = C.STATE['attempt']
  assert C.planned_relaunch(a, [wk(65, 65 * ACC)] * 8) is True and len(stops) == 1
  monkeypatch.setattr(C, 'observe', lambda a: [wk(65, 65 * ACC + 3)] * 8)   # all still running, 3 microbatches into 66
  C.finish_planned_relaunch(a)
  assert len(stops) == 1 and 'planned_relaunch' not in a and 'stop_results' not in a and 'attempt' in C.STATE
  assert (tmp_path / 'relaunch-request.json').exists()   # the request stays armed for the next commit


def test_staged_period_checkpoints_are_discovered(ctl, monkeypatch):
  """B's running attempt still saves every 5 after the plan moved to 2 (Codex #2, Fable #1)."""
  monkeypatch.setattr(C, 'PERIOD', 2)
  a = dict(C.STATE['attempt'], resolved_plan=dict(checkpoint_period=5))
  read = []
  monkeypatch.setattr(C, 'checkpoint_committed', lambda k, final=False, periods=None: read.append((k, tuple(sorted(periods or ())))) or k == 45)
  monkeypatch.setattr(C, 'apply_retention', lambda a: None)
  C.STATE['checkpoints'] = {}
  C.note_checkpoints(46, a)
  assert '45' in C.STATE['checkpoints'] and all(p == (2, 5) for _, p in read)


def test_restore_baseline_takes_the_newest_committed_of_any_cadence(ctl, monkeypatch):
  """Codex #3: a known older (35) must not beat an unrecorded newer on-cadence checkpoint (36)."""
  monkeypatch.setattr(C, 'PERIOD', 2)
  C.STATE['checkpoints'] = {'35': dict(committed_seen_at=1.0)}
  C.STATE['last_optimizer_step'] = 37
  monkeypatch.setattr(C, 'checkpoint_committed', lambda k, final=False, periods=None: k in (35, 36))
  assert C.restore_baseline() == 36


def test_affinity_puts_the_own_slice_first(ctl, monkeypatch):
  ready = [('v6e32:0', v6('rebecca-v6a', 'a')), ('mine:0', v6('rebecca-mine', 'm'))]
  launched = tick_setup(monkeypatch, C.RUN, ready)
  C.STATE['prefer_rid'] = dict(rid='mine:0', until=C.time.time() + 600)
  C.tick()
  assert launched == ['mine:0']



def test_only_the_two_newest_verified_checkpoints_are_kept(ctl):
  """User 2026-10-22: 'Yes, latest two verified' (frequent preemptions verify one checkpoint per relaunch)."""
  C.STATE['checkpoints'] = {str(k): dict(committed_seen_at=1.0, restore_verified=k in (45, 60, 65, 70)) for k in (45, 60, 65, 70, 71, 72, 73, 74)}
  delete, keep = C.retention_plan(dict(restore_actual=dict(optimizer_step=72), restore_step_estimate=72))
  assert {65, 70} <= keep and 45 not in keep and 60 not in keep and 45 in delete and 60 in delete
  assert {72, 73, 74} <= keep and 71 in delete   # latest 3 and the live resume point stay



def test_the_sft_outranks_the_rlvr_runs(ctl):
  """User 2026-10-22: the OpenR1-Math SFT joins the pool first (SFT > A > B > C); running attempts are never stopped."""
  prio = ['SFT', 'A', 'B', 'C']
  sft = dict(at=1000.0, waiting=True, placed=False, target=None, usable=['v5p-64', 'v5p-32', 'v6e-32'])
  intents = dict(SFT=sft, A=dict(sft, usable=ALL4), B=dict(sft, usable=ALL4))
  free = [('v6e32:0', 'v6e-32')]
  assert C.pool_choice('A', prio, intents, free, 1010.0, {'SFT', 'A', 'B'}) is None         # the SFT is waiting and can use it
  assert C.pool_choice('SFT', prio, intents, free, 1010.0, {'SFT', 'A', 'B'}) == 'v6e32:0'
  assert C.pool_choice('A', prio, intents, [('v6e64:0', 'v6e-64')], 1010.0, {'SFT', 'A', 'B'}) == 'v6e64:0'   # SFT cannot use a v6e-64
  intents['SFT'] = dict(at=1000.0, waiting=False, placed=True, target='v5p64:0')
  assert C.pool_choice('A', prio, intents, free, 1010.0, {'SFT', 'A', 'B'}) == 'v6e32:0'    # SFT placed: A goes
  assert C.pool_choice('A', prio, dict(intents, SFT=sft), free, 1010.0, {'A', 'B'}) == 'v6e32:0'   # SFT unit stopped: ignored



def test_stale_progress_withdraws_the_planned_stop(ctl, monkeypatch, tmp_path):
  """Codex round 3 #1: the dispatch-time observation must be fresh against the worker's own update time."""
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  monkeypatch.setattr(C, 'observe', lambda a: [wk(65, 65 * ACC, age=C.RELAUNCH_WINDOW + 5)] * 8)
  a = C.STATE['attempt']
  assert C.planned_relaunch(a, [wk(65, 65 * ACC)] * 8) is True and not stops
  assert 'planned_relaunch' not in a and 'attempt' in C.STATE and (tmp_path / 'relaunch-request.json').exists()


def test_restart_with_an_armed_plan_revalidates_before_stopping(ctl, monkeypatch, tmp_path):
  """Codex round 3 #2: planned_relaunch persisted with stop_attempts=0, controller restarted, training went on."""
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  a = C.STATE['attempt']
  a['planned_relaunch'] = dict(at=0.0, checkpoint=65, accumulation=ACC, request=dict(after_step=65), stop_attempts=0)
  monkeypatch.setattr(C, 'observe', lambda a: [wk(66, 66 * ACC)] * 8)
  C.finish_planned_relaunch(a)
  assert not stops and 'planned_relaunch' not in a and 'attempt' in C.STATE



def test_planned_stop_carries_a_remote_deadline(ctl, monkeypatch, tmp_path):
  """Codex round 4: the deadline is enforced on each host, anchored to step N's update time."""
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  assert C.planned_relaunch(C.STATE['attempt'], [wk(65, 65 * ACC)] * 8) is True
  assert stops and stops[0] is not None and stops[0] <= C.time.time() - 30 + C.RELAUNCH_DEADLINE + 1
  cmds = []
  monkeypatch.setattr(C, 'ssh', lambda n, w: ['ssh', str(w)])
  monkeypatch.setattr(C, 'parallel', lambda fn, n: [fn(0)])
  monkeypatch.setattr(C.subprocess, 'run', lambda cmd, **kw: cmds.append(cmd[-1]) or subprocess.CompletedProcess(cmd, 0, 'FROZEN\nactive\n', ''))
  monkeypatch.setattr(C, 'stop_workers', REAL_STOP)
  ok, res = C.stop_workers(dict(node=node(OLD), claim=dict(run_id='a' * 32)), deadline=1792690000)
  unit = C.unit_name(dict(claim=dict(run_id='a' * 32)), 0)
  assert cmds[0].startswith("sudo -n sh -c 'cg=$(systemctl show -p ControlGroup --value %s)" % unit)
  assert '[ "$(date +%s)" -lt 1792690000 ] || exit 3; for p in $(cat "$f"); do kill -STOP "$p"; done; echo FROZEN;' in cmds[0]
  assert res == ['active frozen'] and ok is False   # frozen but not yet stopped: unconfirmed
  cmds.clear()
  monkeypatch.setattr(C.subprocess, 'run', lambda cmd, **kw: cmds.append(cmd[-1]) or subprocess.CompletedProcess(cmd, 0, 'inactive\n', ''))
  C.stop_workers(dict(node=node(OLD), claim=dict(run_id='a' * 32)))
  assert cmds[0].startswith('sudo -n systemctl stop ')   # unplanned stops are unchanged



def test_a_freeze_is_never_withdrawn(ctl, monkeypatch, tmp_path):
  """Codex round 6 #2: SIGSTOP landed but the stop failed; later observations look stale; keep stopping, never withdraw."""
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  calls = []
  results = [(False, ['active frozen'] * 8), (True, ['inactive'] * 8)]
  monkeypatch.setattr(C, 'stop_workers', lambda a, deadline=None: calls.append(deadline) or results.pop(0))
  a = C.STATE['attempt']
  assert C.planned_relaunch(a, [wk(65, 65 * ACC)] * 8) is True and a['planned_relaunch']['frozen_any']
  monkeypatch.setattr(C, 'observe', lambda a: [wk(65, 65 * ACC, age=C.RELAUNCH_WINDOW + 60)] * 8)   # frozen: progress ages
  C.finish_planned_relaunch(a)
  assert calls[0] is not None and calls[1] is None   # the second stop needs no deadline: nothing can progress
  assert 'attempt' not in C.STATE and 'not a failure' in C.STATE['reason']



def test_uncertain_freeze_is_finished_not_withdrawn(ctl, monkeypatch, tmp_path):
  """Codex round 7: a dispatched stop timed out without a FROZEN acknowledgement (or a restart lost it)."""
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  calls = []
  results = [(False, ['error: timeout'] * 8), (True, ['inactive'] * 8)]
  monkeypatch.setattr(C, 'stop_workers', lambda a, deadline=None: calls.append(deadline) or results.pop(0))
  a = C.STATE['attempt']
  assert C.planned_relaunch(a, [wk(65, 65 * ACC)] * 8) is True and a['planned_relaunch']['stop_attempts'] == 1
  monkeypatch.setattr(C, 'observe', lambda a: [wk(65, 65 * ACC, age=C.RELAUNCH_WINDOW + 60)] * 8)
  monkeypatch.setattr(C, 'verified_unfrozen', lambda a: False)   # a host shows a stopped process, or cannot tell
  C.finish_planned_relaunch(a)   # marks frozen_any instead of withdrawing, and finishes the stop at once without a deadline
  assert calls[1] is None and 'attempt' not in C.STATE and C.STATE['planned_relaunches'][-1]['checkpoint'] == 65


def test_verified_clear_dispatch_may_withdraw(ctl, monkeypatch, tmp_path):
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  monkeypatch.setattr(C, 'stop_workers', lambda a, deadline=None: (False, ['active'] * 8))   # deadline passed: nothing ran
  a = C.STATE['attempt']
  C.planned_relaunch(a, [wk(65, 65 * ACC)] * 8)
  monkeypatch.setattr(C, 'observe', lambda a: [wk(65, 65 * ACC + 2)] * 8)   # training moved on
  C.finish_planned_relaunch(a)   # verified_unfrozen() is True (fixture): withdraw
  assert 'planned_relaunch' not in a and 'attempt' in C.STATE


def test_timeout_keeps_a_received_frozen_line(ctl, monkeypatch):
  def run(cmd, **kw):
    raise subprocess.TimeoutExpired(cmd, 180, output=b'FROZEN\n')
  monkeypatch.setattr(C, 'ssh', lambda n, w: [])
  monkeypatch.setattr(C, 'parallel', lambda fn, n: [fn(0)])
  monkeypatch.setattr(C.subprocess, 'run', run)
  monkeypatch.setattr(C, 'stop_workers', REAL_STOP)
  ok, res = C.stop_workers(dict(node=node(OLD), claim=dict(run_id='a' * 32)), deadline=1792690000)
  assert res == ['error: timeout frozen'] and not ok



def test_known_freeze_is_finished_even_when_unobservable(ctl, monkeypatch, tmp_path):
  """Codex round 8 #2: frozen_any set, telemetry down: stop anyway (frozen workers cannot progress), no deadline."""
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  a = C.STATE['attempt']
  a['planned_relaunch'] = dict(at=0.0, checkpoint=65, accumulation=ACC, request=dict(after_step=65), stop_attempts=1, frozen_any=True)
  monkeypatch.setattr(C, 'observe', lambda a: (_ for _ in ()).throw(RuntimeError('ssh down')))
  C.finish_planned_relaunch(a)
  assert stops == [None] and 'attempt' not in C.STATE


def freeze_probe_command():
  cmds = []
  real = C.subprocess.run
  C.ssh, C.parallel = (lambda n, w: []), (lambda fn, n: [fn(0)])
  return cmds


@pytest.mark.parametrize('case,stat_files,expect', [
    ('all running', {'101': '101 (python3) S 1', '102': '102 (sh) R 1'}, 'CLEAR'),
    ('one frozen', {'101': '101 (python3) T 1', '102': '102 (sh) S 1'}, 'FROZEN'),
    ('cannot read any state', {}, 'UNKNOWN'),
    ('one readable, one unreadable but present', {'101': '101 (python3) S 1', '102': None}, 'UNKNOWN'),
    ('one readable, one vanished', {'101': '101 (python3) S 1', '102': 'GONE'}, 'CLEAR'),
    ('comm with spaces and parens', {'101': '101 (py (x) y) R 1', '102': '102 (sh) S 1'}, 'CLEAR'),
])
def test_freeze_probe_script(ctl, monkeypatch, tmp_path, case, stat_files, expect):
  """Codex round 8 #1: run the real probe script against a fake cgroup and /proc (paths rewritten into tmp_path)."""
  captured = []
  monkeypatch.setattr(C, 'ssh', lambda n, w: [])
  monkeypatch.setattr(C, 'parallel', lambda fn, n: [fn(0)])
  monkeypatch.setattr(C.subprocess, 'run', lambda cmd, **kw: captured.append(cmd[-1]) or subprocess.CompletedProcess(cmd, 0, 'CLEAR\n', ''))
  C.verified_unfrozen(dict(node={}, claim=dict(run_id='f' * 32)))
  monkeypatch.undo()
  script = captured[0]
  (tmp_path / 'cg').mkdir(); (tmp_path / 'cg' / 'cgroup.procs').write_text('101\n102\n')
  (tmp_path / 'proc').mkdir()
  for pid, st in stat_files.items():
    if st == 'GONE':
      continue   # vanished: no /proc/<pid> at all
    (tmp_path / 'proc' / pid).mkdir()
    if st is not None:   # None: /proc/<pid> exists but its stat cannot be read
      (tmp_path / 'proc' / pid / 'stat').write_text(st + '\n')
  bin_ = tmp_path / 'bin'; bin_.mkdir()
  (bin_ / 'systemctl').write_text('#!/bin/sh\necho /cg\n'); (bin_ / 'systemctl').chmod(0o755)
  script = script.replace('/sys/fs/cgroup', str(tmp_path)).replace('/proc/', str(tmp_path / 'proc') + '/')
  out = subprocess.run(['sh', '-c', script], capture_output=True, text=True, env={'PATH': str(bin_) + ':/usr/bin:/bin'}).stdout.strip()
  assert out == expect, (case, out)



def test_a_fresh_restore_is_not_a_boundary(ctl, monkeypatch, tmp_path):
  """Fable final check #2: the RESTORED record also has optimizer_step=N and microbatch=N*accum."""
  stops, _ = relaunch_setup(ctl, monkeypatch, tmp_path, 65)
  assert C.planned_relaunch(C.STATE['attempt'], [wk(65, 65 * ACC, phase='RESTORED')] * 8) is False and not stops


def test_limits_follow_the_fastest_observed_step(ctl):
  """Fable final check #1: window <= 0.4x and deadline <= 0.6x of the attempt's fastest step."""
  a = dict(C.STATE['attempt'])
  assert C.relaunch_limits(a) == (C.RELAUNCH_WINDOW, C.RELAUNCH_DEADLINE)
  a['min_step_s'] = 300.0
  assert C.relaunch_limits(a) == (120.0, 180.0)
  a['min_step_s'] = 900.0
  assert C.relaunch_limits(a) == (C.RELAUNCH_WINDOW, C.RELAUNCH_DEADLINE)



def test_fastest_step_is_tracked_from_progress(ctl, monkeypatch):
  a = C.STATE['attempt']
  monkeypatch.setattr(C, 'capture_provenance', lambda att: None)
  monkeypatch.setattr(C, 'note_checkpoints', lambda step, att=None: None)
  monkeypatch.setattr(C, 'verify_wandb', lambda: None)
  monkeypatch.setattr(C.STORE, 'observe', lambda *x, **k: None)
  monkeypatch.setattr(C, 'verify_restore', lambda att, step: None)
  a.update(restore_actual=dict(run_id=a['claim']['run_id'], optimizer_step=49), restore_check=dict(result='ACCEPTED'))
  t0 = 1000.0
  for step, t in ((50, t0), (51, t0 + 500), (52, t0 + 900)):
    live = [dict(exited=False, active=True, restore=None, guard_failure=None, ready=None, unit={}, tail='', status=dict(exit_code=None),
                 progress=dict(phase='TRAINING', optimizer_step=step, microbatch=step * 8, observed_at=t), hbm=None) for _ in range(8)]
    monkeypatch.setattr(C, 'observe', lambda att, live=live: live)
    C.observe_attempt(a, [node(OLD)], 'ACTIVE')
  assert a['min_step_s'] == 400.0 and a['last_step_obs'] == [52, t0 + 900]



def test_milestones_lose_only_their_optimizer_state_once_out_of_the_full_keep_set(ctl, monkeypatch):
  """User 2026-10-23: every-50th milestones are kept as weights only; latest 3, final, pinned, the two newest verified and
  the live restore point keep their full state."""
  monkeypatch.setitem(C.PLAN['durability']['retention'], 'milestone_weights_only', True)
  C.STATE['checkpoints'] = {str(k): dict(committed_seen_at=1.0, restore_verified=k in (45, 60)) for k in (45, 50, 60, 62, 63, 64)}
  assert C.strip_plan(None) == [50]
  C.STATE['checkpoints'] = {str(k): dict(committed_seen_at=1.0, restore_verified=k == 5) for k in (5, 50, 60, 65, 70)}
  assert C.strip_plan(None) == [50]
  assert C.strip_plan(dict(restore_actual=dict(optimizer_step=50), restore_step_estimate=50)) == []   # live resume point
  C.STATE['checkpoints'] = {str(k): dict(committed_seen_at=1.0) for k in (50, 100, 101, 102)}
  assert C.strip_plan(None) == [50, 100]                  # latest 2 only (user 2026-10-25)
  C.STATE['checkpoints']['50']['weights_only_at'] = C.STATE['checkpoints']['100']['weights_only_at'] = 2.0
  assert C.strip_plan(None) == []                         # done once
  monkeypatch.setitem(C.PLAN['durability']['retention'], 'milestone_weights_only', False)
  C.STATE['checkpoints'] = {str(k): dict(committed_seen_at=1.0) for k in (50, 60, 61, 62)}
  assert C.strip_plan(None) == []


def test_a_stripped_or_half_stripped_milestone_is_never_a_restore_point(ctl):
  C.STATE['checkpoints'] = {'50': dict(committed_seen_at=1.0, weights_only_at=2.0), '100': dict(committed_seen_at=1.0, weights_only_started_at=2.0)}
  assert C.checkpoint_committed(50) is False and C.checkpoint_committed(100) is False


def test_retention_keeps_stripped_milestones(ctl, monkeypatch):
  monkeypatch.setitem(C.PLAN['durability']['retention'], 'milestone_weights_only', True)
  C.STATE['checkpoints'] = {str(k): dict(committed_seen_at=1.0) for k in (50, 60, 61, 62)}
  C.STATE['checkpoints']['50']['weights_only_at'] = 2.0
  delete, keep = C.retention_plan(None)
  assert 50 in keep and 50 not in delete



def test_a_pending_run_strips_milestones_without_an_attempt(ctl, monkeypatch):
  monkeypatch.setitem(C.PLAN['durability']['retention'], 'milestone_weights_only', True)
  C.STATE['checkpoints'] = {str(k): dict(committed_seen_at=1.0) for k in (50, 60, 61, 62)}
  done = []
  monkeypatch.setattr(C, 'strip_optimizer_state', lambda k, newest: done.append((k, newest)))
  C.apply_milestone_strips(None)
  assert done == [(50, 62)]



def test_latest_two_are_kept_and_a_held_run_applies_retention(ctl, monkeypatch):
  """User 2026-10-25: 'RLVR keep latest 2'; applied without an attempt too."""
  C.STATE['checkpoints'] = {str(k): dict(committed_seen_at=1.0, restore_verified=k in (9, 10)) for k in (9, 10, 13, 14, 15)}
  delete, keep = C.retention_plan(None)
  assert delete == [13] and {9, 10, 14, 15} <= keep
  done = []
  monkeypatch.setattr(C, 'delete_checkpoint', lambda k, newest, keep: done.append((k, newest)))
  C.apply_retention(None)
  assert done == [(13, 15)]
