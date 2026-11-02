"""Move Jobman capacity slots between experiments: the board assignment and the central capacity reservation together.

Fixes the pattern flagged by the 2026-10-21 Codex/Fable reviews of the one-off assign_*/lend_*/return_* scripts:
- both registries are read, validated and written under ONE `request_lock` (the lock the RLVR queue_gate also holds
  while editing the central config), so concurrent writers cannot lose each other's change;
- expected ownership is checked in BOTH registries before anything is written (board holders and reservation owner
  must be in `expect_from`, or already the target);
- slots held by an active Jobman claim of another experiment are refused unless `allow_claimed=True`;
- original files are backed up with exclusive, unique names (never overwritten on a rerun);
- writes use unique temp files + os.replace, after an intent journal that records both originals, so a failure between
  the two writes can be reconciled with `reconcile(journal)`;
- capacity requests, queues and claims are never touched (reassign only).

Usage (CLI):
  capacity_handoff.py move --to EXP --unit UNIT --from EXP [--from EXP ...] --note "user: '...'" [--add-accelerator v6e-32] RID [RID ...]
  capacity_handoff.py check [RID ...]          # board vs central consistency (all reservations if no RID)
  capacity_handoff.py reconcile JOURNAL        # restore both registries from a journal after a partial write
Add --dry-run to `move` to validate and print without writing.
"""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import yaml

CENTRAL = Path('/home/rebecca/controller/central-recovery-20260920/config.json')
JOURNALS = Path('/home/rebecca/controller/capacity-handoff/journal')
ACTIVE_CLAIM = {'RUNNING', 'UNKNOWN', 'LAUNCHING'}


def _atomic_write(path, text):
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _exclusive_backup(directory, stem, text):
    directory.mkdir(parents=True, exist_ok=True)
    name = directory / f'{stem}.{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}.{os.getpid()}'
    with open(name, 'x') as f:   # never overwrite an earlier backup
        f.write(text)
    return name


def plan_move(board, central, rids, to_exp, to_unit, expect_from, note, add_accelerator=None, claims=None):
    """Pure function: validate and return (new_board, new_central, changes). Raises ValueError on any conflict."""
    allowed = set(expect_from) | {to_exp}
    exps = {e['id']: e for e in board['experiments']}
    if to_exp not in exps:
        raise ValueError(f'target experiment {to_exp} is not on the board')
    problems = []
    for rid in rids:
        holders = [e['id'] for e in board['experiments'] if rid in e.get('assigned_resource_ids', [])]
        if not set(holders) <= allowed:
            problems.append(f'{rid}: board holders {holders} not in {sorted(allowed)}')
        owners = [x.get('experiment_id') for x in central['capacity_reservations'] if x.get('resource_id') == rid]
        if len(owners) > 1:
            problems.append(f'{rid}: {len(owners)} central reservations')
        if owners and owners[0] not in allowed:
            problems.append(f'{rid}: central reservation owner {owners[0]} not in {sorted(allowed)}')
        for c in (claims or {}).get(rid, []):
            if c['experiment_id'] != to_exp:
                problems.append(f'{rid}: active claim {c["run_id"][:12]} ({c["state"]}) by {c["experiment_id"]}')
    if problems:
        raise ValueError('refusing handoff:\n  ' + '\n  '.join(problems))
    new_board = json.loads(json.dumps(board))
    new_central = json.loads(json.dumps(central))
    changes = []
    for e in new_board['experiments']:
        if e['id'] != to_exp and set(rids) & set(e.get('assigned_resource_ids', [])):
            before = list(e['assigned_resource_ids'])
            e['assigned_resource_ids'] = [r for r in before if r not in rids]
            changes.append(('board-remove', e['id'], sorted(set(before) - set(e['assigned_resource_ids']))))
    target = next(e for e in new_board['experiments'] if e['id'] == to_exp)
    added = [r for r in rids if r not in target.setdefault('assigned_resource_ids', [])]
    target['assigned_resource_ids'] += added
    if added:
        changes.append(('board-add', to_exp, added))
    if add_accelerator and add_accelerator not in target.setdefault('compatible_accelerators', []):
        target['compatible_accelerators'].append(add_accelerator)
        changes.append(('board-accelerator', to_exp, add_accelerator))
    for rid in rids:
        x = next((x for x in new_central['capacity_reservations'] if x.get('resource_id') == rid), None)
        if x is None:
            new_central['capacity_reservations'].append(dict(experiment_id=to_exp, unit=to_unit, resource_id=rid, note=note))
            changes.append(('reservation-add', rid, to_exp))
        elif (x.get('experiment_id'), x.get('unit')) != (to_exp, to_unit):
            prev = x.get('experiment_id')
            x.update(experiment_id=to_exp, unit=to_unit, note=note + ' Before: ' + x.get('note', ''))
            changes.append(('reservation-move', rid, f'{prev} -> {to_exp}'))
    return new_board, new_central, changes


def active_claims(rids):
    from jobman.database import Database
    from jobman.external import ExternalRuns
    out = {}
    for r in ExternalRuns(Database()).rows():
        if r['resource_id'] in rids and r['state'] in ACTIVE_CLAIM:
            out.setdefault(r['resource_id'], []).append(dict(r))
    return out


def move(rids, to_exp, to_unit, expect_from, note, add_accelerator=None, allow_claimed=False, dry_run=False):
    from jobman.board import BoardRegistry, default_registry_path
    from jobman.board_assignments import request_lock
    from jobman.database import Database
    db = Database()
    board_path = default_registry_path(db)
    with request_lock(db.root):
        board_raw, central_raw = board_path.read_text(), CENTRAL.read_text()
        board, central = yaml.safe_load(board_raw), json.loads(central_raw)
        claims = {} if allow_claimed else active_claims(set(rids))
        new_board, new_central, changes = plan_move(board, central, rids, to_exp, to_unit, expect_from, note,
                                                    add_accelerator, claims)
        BoardRegistry.model_validate(new_board)
        if dry_run or not changes:
            return dict(dry_run=dry_run, changes=changes)
        stem = 'handoff-' + to_exp[:48]
        b1 = _exclusive_backup(JOURNALS, stem + '.board', board_raw)
        b2 = _exclusive_backup(JOURNALS, stem + '.central', central_raw)
        journal = _exclusive_backup(JOURNALS, stem + '.journal.json', json.dumps(dict(
            at=time.time(), rids=rids, to=to_exp, unit=to_unit, expect_from=expect_from, note=note, changes=changes,
            board_path=str(board_path), board_backup=str(b1), central_path=str(CENTRAL), central_backup=str(b2),
            phase='writing'), indent=1))
        _atomic_write(board_path, yaml.safe_dump(new_board, sort_keys=False))
        _atomic_write(CENTRAL, json.dumps(new_central, indent=1) + '\n')
        j = json.loads(journal.read_text()); j['phase'] = 'committed'
        _atomic_write(journal, json.dumps(j, indent=1))
        return dict(changes=changes, journal=str(journal))


def check(rids=None):
    from jobman.board import default_registry_path
    from jobman.database import Database
    board = yaml.safe_load(default_registry_path(Database()).read_text())
    central = json.loads(CENTRAL.read_text())
    owner = {}
    for e in board['experiments']:
        for r in e.get('assigned_resource_ids', []):
            owner.setdefault(r, []).append(e['id'])
    res = {}
    for x in central['capacity_reservations']:
        res.setdefault(x.get('resource_id'), []).append(x.get('experiment_id'))
    keys = rids or sorted(res)
    issues = []
    for r in keys:
        if len(owner.get(r, [])) > 1: issues.append((r, 'multiple board owners', owner[r]))
        if len(res.get(r, [])) > 1: issues.append((r, 'multiple reservations', res[r]))
        if res.get(r) and owner.get(r) and set(res[r]) != set(owner[r]): issues.append((r, 'board != central', owner[r], res[r]))
        if res.get(r) and not owner.get(r): issues.append((r, 'reservation without board owner', res[r]))
    return issues


def reconcile(journal_path):
    """Restore both registries from a journal whose phase is not 'committed' (partial write)."""
    from jobman.board_assignments import request_lock
    from jobman.database import Database
    j = json.loads(Path(journal_path).read_text())
    if j.get('phase') == 'committed':
        raise ValueError('journal is committed; nothing to reconcile')
    with request_lock(Database().root):
        _atomic_write(Path(j['board_path']), Path(j['board_backup']).read_text())
        _atomic_write(Path(j['central_path']), Path(j['central_backup']).read_text())
    j['phase'] = 'reconciled'
    _atomic_write(Path(journal_path), json.dumps(j, indent=1))
    return j


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = ap.add_subparsers(dest='cmd', required=True)
    m = sp.add_parser('move')
    m.add_argument('--to', required=True); m.add_argument('--unit', required=True)
    m.add_argument('--from', dest='expect_from', action='append', default=[])
    m.add_argument('--note', required=True); m.add_argument('--add-accelerator')
    m.add_argument('--allow-claimed', action='store_true'); m.add_argument('--dry-run', action='store_true')
    m.add_argument('rids', nargs='+')
    c = sp.add_parser('check'); c.add_argument('rids', nargs='*')
    r = sp.add_parser('reconcile'); r.add_argument('journal')
    a = ap.parse_args()
    if a.cmd == 'move':
        print(json.dumps(move(a.rids, a.to, a.unit, a.expect_from, a.note, a.add_accelerator, a.allow_claimed, a.dry_run), indent=1))
    elif a.cmd == 'check':
        issues = check(a.rids or None)
        print(json.dumps(issues, indent=1) if issues else 'consistent')
        raise SystemExit(1 if issues else 0)
    else:
        print(json.dumps(reconcile(a.journal), indent=1))


if __name__ == '__main__':
    main()
