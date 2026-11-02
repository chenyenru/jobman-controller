"""CPU tests for capacity_handoff. They only use temp copies; the live board and central config are read, never written."""
import json
import shutil

import pytest
import yaml

import capacity_handoff as ch

BOARD = {'experiments': [
    {'id': 'old', 'assigned_resource_ids': ['s:0', 's:1', 'keep:0']},
    {'id': 'new', 'assigned_resource_ids': [], 'compatible_accelerators': ['v6e-8']},
    {'id': 'other', 'assigned_resource_ids': ['x:0']},
]}
CENTRAL = {'capacity_reservations': [
    {'experiment_id': 'old', 'unit': 'old.service', 'resource_id': 's:0', 'note': 'n'},
    {'experiment_id': 'other', 'unit': 'o.service', 'resource_id': 'x:0', 'note': 'n'},
]}


def test_moves_board_and_reservations_together():
    b, c, changes = ch.plan_move(BOARD, CENTRAL, ['s:0', 's:1'], 'new', 'new.service', ['old'], 'user: move',
                                 add_accelerator='v6e-32')
    ex = {e['id']: e for e in b['experiments']}
    assert ex['old']['assigned_resource_ids'] == ['keep:0']
    assert ex['new']['assigned_resource_ids'] == ['s:0', 's:1']
    assert 'v6e-32' in ex['new']['compatible_accelerators']
    res = {x['resource_id']: x for x in c['capacity_reservations']}
    assert res['s:0']['experiment_id'] == 'new' and res['s:0']['unit'] == 'new.service' and 'Before: n' in res['s:0']['note']
    assert res['s:1']['experiment_id'] == 'new'          # added
    assert res['x:0']['experiment_id'] == 'other'        # untouched
    assert BOARD['experiments'][0]['assigned_resource_ids'] == ['s:0', 's:1', 'keep:0']   # inputs not mutated


def test_refuses_unexpected_board_owner():
    with pytest.raises(ValueError, match='board holders'):
        ch.plan_move(BOARD, CENTRAL, ['x:0'], 'new', 'new.service', ['old'], 'n')


def test_refuses_unexpected_reservation_owner_even_if_board_ok():
    central = json.loads(json.dumps(CENTRAL))
    central['capacity_reservations'][0]['experiment_id'] = 'other'   # board says old, central says other
    with pytest.raises(ValueError, match='central reservation owner'):
        ch.plan_move(BOARD, central, ['s:0'], 'new', 'new.service', ['old'], 'n')


def test_refuses_duplicate_reservations():
    central = json.loads(json.dumps(CENTRAL))
    central['capacity_reservations'].append(dict(CENTRAL['capacity_reservations'][0]))
    with pytest.raises(ValueError, match='2 central reservations'):
        ch.plan_move(BOARD, central, ['s:0'], 'new', 'new.service', ['old'], 'n')


def test_refuses_active_claim_of_another_experiment():
    claims = {'s:0': [dict(experiment_id='old', run_id='abcdef123456789', state='RUNNING')]}
    with pytest.raises(ValueError, match='active claim'):
        ch.plan_move(BOARD, CENTRAL, ['s:0'], 'new', 'new.service', ['old'], 'n', claims=claims)
    own = {'s:0': [dict(experiment_id='new', run_id='abcdef123456789', state='RUNNING')]}
    ch.plan_move(BOARD, CENTRAL, ['s:0'], 'new', 'new.service', ['old'], 'n', claims=own)   # target's own claim is fine


def test_idempotent_second_run_has_no_changes():
    b, c, _ = ch.plan_move(BOARD, CENTRAL, ['s:0', 's:1'], 'new', 'new.service', ['old'], 'n')
    _, _, changes = ch.plan_move(b, c, ['s:0', 's:1'], 'new', 'new.service', ['old'], 'n')
    assert changes == []


def test_move_end_to_end_on_temp_copies(tmp_path, monkeypatch):
    from jobman.board import default_registry_path
    from jobman.database import Database
    live_board = default_registry_path(Database())
    board_copy = tmp_path / 'control-board.yaml'; shutil.copy(live_board, board_copy)
    central_copy = tmp_path / 'config.json'; shutil.copy(ch.CENTRAL, central_copy)
    live_board_before, live_central_before = live_board.read_text(), ch.CENTRAL.read_text()
    monkeypatch.setenv('JOBMAN_BOARD_REGISTRY', str(board_copy))
    monkeypatch.setattr(ch, 'CENTRAL', central_copy)
    monkeypatch.setattr(ch, 'JOURNALS', tmp_path / 'journal')
    monkeypatch.setattr(ch, 'active_claims', lambda rids: {})
    board = yaml.safe_load(board_copy.read_text())
    # pick a real slot and its real owner from the copy, move it to another real experiment and back
    src = next(e for e in board['experiments'] if e.get('assigned_resource_ids'))
    rid = src['assigned_resource_ids'][0]
    dst = next(e for e in board['experiments'] if e['id'] != src['id'])
    out = ch.move([rid], dst['id'], 'test.service', [src['id']], 'test note')
    assert out['changes'] and json.loads(open(out['journal']).read())['phase'] == 'committed'
    moved = yaml.safe_load(board_copy.read_text())
    assert rid in next(e for e in moved['experiments'] if e['id'] == dst['id'])['assigned_resource_ids']
    assert rid not in next(e for e in moved['experiments'] if e['id'] == src['id'])['assigned_resource_ids']
    res = [x for x in json.loads(central_copy.read_text())['capacity_reservations'] if x['resource_id'] == rid]
    assert len(res) == 1 and res[0]['experiment_id'] == dst['id']
    backups = sorted((tmp_path / 'journal').iterdir())
    assert len([p for p in backups if '.board.' in p.name]) == 1
    # second identical run: no writes, no new backups
    assert ch.move([rid], dst['id'], 'test.service', [src['id']], 'test note')['changes'] == []
    assert sorted((tmp_path / 'journal').iterdir()) == backups
    # live registries untouched
    assert live_board.read_text() == live_board_before and ch_live_central_unchanged(live_central_before)


def ch_live_central_unchanged(before):
    from pathlib import Path
    return Path('/home/rebecca/controller/central-recovery-20260920/config.json').read_text() == before


def test_reconcile_restores_both(tmp_path, monkeypatch):
    b = tmp_path / 'b.yaml'; c = tmp_path / 'c.json'
    b.write_text('changed'); c.write_text('changed')
    bb = tmp_path / 'b.bak'; cb = tmp_path / 'c.bak'; bb.write_text('orig-b'); cb.write_text('orig-c')
    j = tmp_path / 'j.json'
    j.write_text(json.dumps(dict(phase='writing', board_path=str(b), board_backup=str(bb), central_path=str(c), central_backup=str(cb))))
    ch.reconcile(j)
    assert b.read_text() == 'orig-b' and c.read_text() == 'orig-c'
    assert json.loads(j.read_text())['phase'] == 'reconciled'
