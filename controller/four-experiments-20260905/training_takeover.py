"""Serialized fleet integration for checkpoint-backed training recovery.

SFT recovery supplies checkpoint validation. Shared inference supplies durable
chunk draining and exact-process absence fencing. Other adapters stay closed.
"""
import json
import time

from jobman.external import ExternalRuns
from jobman.board import build_snapshot, load_registry
from jobman.training_priority import Candidate, Demand, candidates
import sft_recovery as sft
import shared_inference_controller as shared
from sft_assignment_policy import RLVR_PRIORITY_ASSIGNMENTS

ACTIVE = {'RUNNING', 'LAUNCHING', 'UNKNOWN'}


def tick(db, *, launch=False):
    if not launch:
        return []
    store = ExternalRuns(db)
    snapshot = build_snapshot(db, load_registry(db.root/'control-board.yaml'))
    queues = {q['name']: q for q in snapshot['queues']}
    kinds = {e['experiment_id']: e.get('task_kind', 'unknown') for e in snapshot['experiments']}
    lifecycles = {e['experiment_id']: e['lifecycle'] for e in snapshot['experiments']}
    hold_ids = {j['job_id'] for e in snapshot['experiments'] for j in e['jobs']
                if j['role'] == 'CAPACITY_REQUEST'}
    trainer = sft.Adapter(db)
    inference = shared.Adapter(db)
    diagnostics = []
    for eid, spec in sft.SPECS.items():
        runs = store.rows(eid)
        if lifecycles.get(eid) != 'ACTIVE' or any(r['state'] in ACTIVE for r in runs):
            continue
        history = [r for r in runs if r['shard_id'] == sft.shard_for(eid)]
        if not history or history[-1]['state'] != 'LOST':
            continue
        history = trainer.recovery_history(history)
        if not history:
            continue
        owner_by_resource = {r['resource_id']: r for r in store.rows() if r['state'] in ACTIVE}
        options = []
        for raw in snapshot['resources']:
            if raw['resource_id'] in RLVR_PRIORITY_ASSIGNMENTS:
                continue  # User-prioritized RLVR capacity cannot be reclaimed by SFT.
            if raw.get('job_id') not in hold_ids or raw.get('job_status') != 'RUNNING':
                continue
            queue = queues[raw['queue']]
            resource = dict(raw, project=queue['project'], zone=queue['zone'], experiment_id=eid)
            if resource.get('accelerator') != spec['accelerator']:
                continue
            if not sft.capability(resource)[0]:
                continue
            owner = owner_by_resource.get(resource['resource_id'])
            # Only a registered shared-inference adapter can be drained.
            if owner and (kinds.get(owner['experiment_id']) != 'inference'
                          or owner['state'] != 'RUNNING'
                          or not (inference.run_dir(owner)/'run.json').is_file()):
                continue
            options.append((owner is not None, resource['resource_id'], resource, owner))
        for _, rid, resource, owner in sorted(options, key=lambda x: x[:2]):
            record = dict(experiment_id=eid, resource_id=rid, tpu_name=resource['tpu_name'],
                          observed_at=time.time())
            try:
                identity = db.resource_observation_identity(rid)
                if trainer.cloud(resource)['state'] != 'READY':
                    continue
                proof = trainer.probe(resource, history=history, require_idle=False)
                resume = trainer.resume_from_probe(proof, history)
                if resume.get('mode') != 'huggingface':
                    raise RuntimeError('Takeover requires a verified full-state checkpoint, not fresh recomputation')
                demand = Demand(eid, spec['accelerator'], frozenset({resource['zone'].rsplit('-', 1)[0]}), True, True)
                candidate = Candidate(rid, resource['accelerator'], resource['zone'].rsplit('-', 1)[0],
                                      True, identity is not None, 'inference' if owner else 'idle',
                                      owner['claim_token'] if owner else None, bool(owner))
                if not candidates(demand, [candidate]):
                    raise RuntimeError('Candidate failed shared training-priority policy')
                if owner:
                    workers = [w for w in inference.ledger.worker_rows(owner['experiment_id'])
                               if w['identity']['external_run_id'] == owner['run_id'] and w['state'] != 'FENCED']
                    if len(workers) != spec['workers']:
                        raise RuntimeError('Inference lacks exact all-worker registered drain identities')
                    for worker in workers:
                        inference.ledger.request_drain(worker['worker_id'], expected_identity=worker['identity'],
                                                       reason='checkpoint-backed training recovery: '+eid)
                    if db.resource_observation_identity(rid) != identity:
                        raise RuntimeError('Resource identity changed while draining')
                    # Reserve the handoff before ordinary inference can claim
                    # this slot again. The active inference claim still fences
                    # training until its verified absence retires it.
                    path = db.root/'training-takeover-assignments.json'
                    mapping = json.loads(path.read_text()) if path.is_file() else {}
                    mapping[rid] = dict(identity=identity, experiment_id=eid, resume=resume,
                                        observed_at=time.time(), displaced_inference=owner,
                                        phase='DRAINING_INFERENCE')
                    shared.atomic(path, mapping)
                    # This adapter observes cooperative exit and fences only
                    # after its two fresh exact-process absence observations.
                    inference.observe_run(resource, owner)
                    record.update(status='DRAINING_INFERENCE')
                    diagnostics.append(record)
                    break
                # Re-probe after all claims retired; unrelated local owners
                # and remote errors block assignment even when DB says idle.
                idle = trainer.probe(resource, history=history)
                if idle['state'] != 'ABSENT' or not all(w['device_idle'] for w in idle['workers']):
                    raise RuntimeError('Candidate devices are not positively idle')
                if (db.resource_observation_identity(rid) != identity
                        or any(r['state'] in ACTIVE and (r['resource_id'] == rid or r['experiment_id'] == eid)
                               for r in store.rows())):
                    raise RuntimeError('Ownership changed during takeover')
                path = db.root/'training-takeover-assignments.json'
                mapping = json.loads(path.read_text()) if path.is_file() else {}
                mapping[rid] = dict(identity=identity, experiment_id=eid, resume=resume,
                                    observed_at=time.time(), displaced_inference_remains_pending=True)
                shared.atomic(path, mapping)
                record.update(status='ASSIGNED_FOR_VERIFIED_RESUME')
                diagnostics.append(record)
                break  # Normal training adapter performs transactional claim.
            except Exception as exc:
                diagnostics.append(dict(record, status='BLOCKED_TAKEOVER', reason=str(exc)[-800:]))
    return diagnostics
