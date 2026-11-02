"""Coverage-first routing of surplus idle capacity under the fleet lock.

No TPU lifecycle operations or cloud storage access. Runtime adapters retain
all preparation, checkpoint, all-worker idleness and transactional claim gates.
"""
from collections import Counter, deque
from contextlib import nullcontext
import json
import os
import time

from jobman.board import build_snapshot, load_registry
from jobman.board_assignments import _native_training_in_flight, request_lock, read_requests
from jobman.external import ExternalRuns
import board_assignment_dispatch as dispatch
from sft_assignment_policy import effective_assignments, RLVR_PRIORITY_ASSIGNMENTS

MAPPING = 'auto-resource-assignments.json'
ACTIVE = {'RUNNING', 'LAUNCHING', 'UNKNOWN'}


def plan(snapshot, assignments, runs, compatible, *, protected=(), recipients=None, scalable=()):
    """Maximum matching with donor quotas; keep each covered experiment covered.

    READY is only a planning hint. Transfers require a new exact cloud read
    and a positive idle proof at commit. Claims always outrank display routing.
    """
    experiments = {e['experiment_id']: e for e in snapshot['experiments']}
    queues = {q['name']: q for q in snapshot['queues']}
    owners = {r['resource_id']: e['experiment_id'] for e in snapshot['experiments']
              for r in e.get('assigned_resources', [])}
    owners.update(assignments)
    occupied = {r['resource_id'] for r in runs if r['state'] in ACTIVE}
    active_experiments = {r['experiment_id'] for r in runs if r['state'] in ACTIVE}
    for run in runs:
        if run['state'] in ACTIVE:
            owners[run['resource_id']] = run['experiment_id']
    roles = {}
    for e in snapshot['experiments']:
        for job in e.get('jobs', []):
            roles.setdefault(job['job_id'], set()).add(job.get('role'))
    ready = {}
    for raw in snapshot['resources']:
        if (raw.get('cloud_freshness') != 'fresh' or raw.get('cloud_error')
                or raw.get('vm_state') != 'READY'):
            continue
        queue = queues[raw['queue']]
        ready[raw['resource_id']] = dict(raw, project=queue['project'], zone=queue['zone'])
    counts = Counter()
    for rid, resource in ready.items():
        eid = owners.get(rid)
        held = (resource.get('job_status') == 'RUNNING'
                and roles.get(resource.get('job_id')) == {'CAPACITY_REQUEST'})
        if eid in experiments and (rid in occupied or (held and compatible(resource, eid))):
            counts[eid] += 1
    pending = [eid for eid, e in experiments.items()
               if e['lifecycle'] == 'ACTIVE' and counts[eid] == 0
               and (recipients is None or eid in recipients)
               and eid not in active_experiments
               and not _native_training_in_flight(e)]
    # Completed experiments release their entire idle allocation, including
    # the final slot. Active donors retain one usable placement.
    retained = {eid: 0 if e['lifecycle'] == 'COMPLETED' else 1 for eid, e in experiments.items()}
    slots, released = {}, {}
    for rid, resource in ready.items():
        donor = owners.get(rid)
        donor_compatible = donor in experiments and compatible(resource, donor)
        if (rid in protected or rid in occupied or counts[donor] < retained.get(donor, 1) + (1 if donor_compatible else 0)
                or resource.get('job_status') != 'RUNNING'
                or roles.get(resource.get('job_id')) != {'CAPACITY_REQUEST'}
                or donor not in experiments):
            continue
        if experiments[donor]['lifecycle'] == 'COMPLETED':
            released[rid] = (donor, resource)
        targets = [eid for eid in pending if compatible(resource, eid)]
        if targets:
            slots[rid] = (donor, targets)
    # Unit-capacity resource/experiment edges with residual paths avoid greedy
    # starvation when a flexible experiment competes with a constrained one.
    graph = {}
    def edge(a, b, capacity):
        graph.setdefault(a, {})[b] = capacity
        graph.setdefault(b, {})[a] = 0
    source, sink = ('source',), ('sink',)
    for donor in sorted({d for d, _ in slots.values()}):
        edge(source, ('donor', donor, True), max(0, counts[donor] - retained[donor]))
        edge(source, ('donor', donor, False), len(slots))
    for rid, (donor, targets) in sorted(slots.items()):
        edge(('donor', donor, bool(compatible(ready[rid], donor))), ('resource', rid), 1)
        for eid in sorted(targets):
            edge(('resource', rid), ('experiment', eid), 1)
    for eid in sorted(pending):
        edge(('experiment', eid), sink, 1)
    while source in graph:
        previous = {source: None}
        queue = deque([source])
        while queue and sink not in previous:
            node = queue.popleft()
            for target, capacity in graph[node].items():
                if capacity and target not in previous:
                    previous[target] = node
                    queue.append(target)
        if sink not in previous:
            break
        node = sink
        while previous[node] is not None:
            parent = previous[node]
            graph[parent][node] -= 1
            graph[node][parent] += 1
            node = parent
    result = [dict(resource_id=rid, experiment_id=eid, donor_experiment_id=donor)
            for rid, (donor, targets) in sorted(slots.items()) for eid in sorted(targets)
            if graph[('experiment', eid)][('resource', rid)] == 1]
    if result:
        return result
    # Once uncovered work is served, completed capacity can increase shared
    # inference throughput. Recompute after each transfer to balance workers;
    # training and single-run inference never receive duplicate placements.
    extras = [(counts[eid], eid, rid, donor) for rid, (donor, resource) in released.items()
              for eid in scalable if eid in experiments
              and experiments[eid]['lifecycle'] == 'ACTIVE'
              and experiments[eid].get('task_kind') == 'inference'
              and (recipients is None or eid in recipients)
              and not _native_training_in_flight(experiments[eid])
              and compatible(resource, eid)]
    if extras:
        _, eid, rid, donor = min(extras)
        return [dict(resource_id=rid, experiment_id=eid, donor_experiment_id=donor)]
    return []


def tick(db, *, launch=False, cloud=None, idle=dispatch.idle_proof):
    if not launch:
        return []
    import fleet_dispatch as fleet
    import shared_inference_controller as shared
    import sft_recovery as sft
    import rlvr_recovery as rlvr
    shared_enabled = shared.enabled(db)
    # Only adapters consuming dynamic routing and providing all-worker idle
    # proofs may receive capacity. Unsupported workloads fail closed.
    supported = set(sft.SPECS) | set(rlvr.EXPERIMENT_PLANS)
    if shared_enabled:
        supported.update(shared.SPECS.values())
    diagnostics = []
    excluded = set()

    def context(*, locked=False):
        registry = load_registry(db.root/'control-board.yaml')
        snapshot = build_snapshot(db, registry)
        configs = {e.id: e for e in registry.experiments}
        def compatible(resource, eid):
            config = configs.get(eid)
            return bool(config and resource.get('region') in config.allowed_regions
                        and resource.get('accelerator') in config.compatible_accelerators
                        and fleet.capability(dict(resource, experiment_id=eid), shared=shared_enabled)[0])
        with nullcontext() if locked else request_lock(db.root):
            pending = [entry for req in read_requests(db.root)['requests']
                       if req['status'] == 'PENDING' for entry in req['assignments']]
        completed = {e['experiment_id'] for e in snapshot['experiments'] if e['lifecycle'] == 'COMPLETED'}
        protected = {rid for rid, eid in RLVR_PRIORITY_ASSIGNMENTS.items() if eid not in completed}
        protected.update(e['resource_id'] for e in pending)
        # Do not interrupt an in-progress checkpoint-backed recovery handoff.
        path = db.root/'training-takeover-assignments.json'
        if path.is_file():
            protected.update(rid for rid, entry in json.loads(path.read_text()).items()
                             if entry.get('identity') == db.resource_observation_identity(rid)
                             and entry.get('experiment_id') not in completed)
        runs = ExternalRuns(db).rows()
        # Pending manual placements reserve the recipient as well as the slot.
        runs += [dict(e, state='LAUNCHING') for e in pending]
        options = plan(snapshot, effective_assignments(db), runs, compatible,
                       protected=protected | excluded, recipients=supported,
                       scalable=(set(shared.SPECS.values()) - {e['experiment_id'] for e in pending}) if shared_enabled else ())
        return snapshot, options

    # Recompute after each commit/failure: a failed candidate must not consume
    # a donor's spare quota or starve a different compatible pending experiment.
    while True:
        snapshot, options = context()
        if not options:
            break
        choice = options[0]
        rid, eid = choice['resource_id'], choice['experiment_id']
        excluded.add(rid)
        identity = db.resource_observation_identity(rid)
        request = dict(request_id='auto-' + str(time.time_ns()), assignments=[
            dict(resource_id=rid, experiment_id=eid, identity=identity)])
        record = dict(choice, observed_at=time.time())
        try:
            mapping = dispatch.validate_request(db, request, snapshot=snapshot,
                runs=ExternalRuns(db).rows(), cloud=cloud or fleet.observe_cloud, idle=idle,
                capability=lambda r: fleet.capability(r, shared=shared_enabled))
            # Replan after remote I/O. Identity, coverage, lifecycle and manual
            # reservations must still justify the same transfer at commit.
            with request_lock(db.root):
                excluded.remove(rid)
                _, current = context(locked=True)
                excluded.add(rid)
                if choice not in current or db.resource_observation_identity(rid) != identity:
                    raise RuntimeError('Identity, ownership, or allocation demand changed during verification')
                if not 0 <= time.time() - mapping[rid]['observed_at'] < 120:
                    raise RuntimeError('Idle proof expired before routing')
                path = db.root/MAPPING
                saved = json.loads(path.read_text()) if path.is_file() else {}
                saved[rid] = dict(mapping[rid], donor_experiment_id=choice['donor_experiment_id'])
                shared.atomic(path, saved)
                directory = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            donor = next(e for e in snapshot['experiments'] if e['experiment_id'] == choice['donor_experiment_id'])
            reason = ('Completed experiment capacity reassigned to compatible active work'
                      if donor['lifecycle'] == 'COMPLETED' else
                      'Surplus idle capacity assigned to an experiment with no usable resource')
            record.update(status='REALLOCATED', reason=reason)
        except Exception as exc:
            excluded.add(rid)
            record.update(status='BLOCKED_REALLOCATION', reason=str(exc)[-1000:])
        diagnostics.append(record)
    return diagnostics
