"""Fresh, fail-closed dispatch of the four retained experiments.

The fleet loop has no TPU lifecycle commands and no object-store client.
Workload adapters own preparation, resumption and final-artifact validation.
Inventory is diagnostic only: every adapter must recheck cloud and worker
identity/occupancy before committing a claim and issuing a bounded launch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from jobman.board import build_snapshot, load_registry
from jobman.database import Database
from jobman.external import ExternalRuns
import inference_recovery
import inference_worker
import shared_inference_controller
import rlvr_recovery
import sft_recovery
import olmo_v6e64_partitions
import gemma_aime24_k1
import training_takeover
import auto_assignment
import deepscaler_recovery
from sft_assignment_policy import RESOURCE_ASSIGNMENTS, effective_assignments

HERE = Path(__file__).resolve().parent
ACTIVE = {'LAUNCHING', 'RUNNING', 'UNKNOWN'}
MAX_AGE = 300
QWEN = 'qwen3vl-2b-grpo-20260904'
# Full-evaluation replicas must not be relaunched while converting to the
# user's requested shared unfinished-chunk ownership protocol. Observation
# and retention of existing runs continue, as does Qwen training recovery.
PAUSED_REPLICA_ADAPTERS = {'olmo-v4-replica', 'olmo-asia-v6e32-replica'}


def assigned_inventory(snapshot, assignments=None):
    queues = {q['name']: q for q in snapshot['queues']}
    # Generic capacity holds can move between slots in a mixed-work queue.
    # Their historical experiment link does not control the slot assignment.
    capacity_jobs = {j['job_id'] for e in snapshot['experiments']
                     for j in e['jobs'] if j['role'] == 'CAPACITY_REQUEST'}
    result_by_id = {}
    for experiment in snapshot['experiments']:
        for resource in experiment['assigned_resources']:
            rid = resource['resource_id']
            if rid in result_by_id:
                raise RuntimeError('resource assigned to multiple experiments: ' + rid)
            queue = queues[resource['queue']]
            result_by_id[rid] = {
                **resource, 'experiment_id': experiment['experiment_id'],
                'lifecycle': experiment['lifecycle'],
                'zone': queue['zone'], 'project': queue['project'],
                'capacity_hold': resource.get('job_id') in capacity_jobs,
            }
    experiments = {row['experiment_id']: row for row in snapshot['experiments']}
    resources = {row['resource_id']: row for row in snapshot.get('resources', [])}
    # Apply the narrow controller-owned SFT handoff after parsing the board.
    # This both redirects stale assignments and adds temporarily omitted rows.
    for rid, experiment_id in (RESOURCE_ASSIGNMENTS if assignments is None else assignments).items():
        resource = resources.get(rid)
        if resource is None:
            continue
        queue = queues[resource['queue']]
        experiment = experiments.get(experiment_id)
        result_by_id[rid] = {
            **resource, 'experiment_id': experiment_id,
            'lifecycle': experiment['lifecycle'] if experiment else 'ACTIVE',
            'zone': queue['zone'], 'project': queue['project'],
            'capacity_hold': resource.get('job_id') in capacity_jobs,
        }
    return list(result_by_id.values())


def _checked_identity(resource):
    if resource['project'] != 'vision-mix':
        raise RuntimeError('unexpected project')
    name, zone = resource['tpu_name'], resource['zone']
    if not re.fullmatch(r'[a-z][a-z0-9-]+', name or '') or not re.fullmatch(r'[a-z]+-[a-z]+\d+-[a-z]', zone):
        raise RuntimeError('invalid TPU identity')
    return name, zone


def _node_observation(resource, info, observed_at):
    name, zone = resource['tpu_name'], resource['zone']
    node = f'projects/vision-mix/locations/{zone}/nodes/{name}'
    if info.get('acceleratorType') != resource['accelerator']:
        raise RuntimeError('accelerator identity changed')
    if info.get('name') not in (node, name):
        # Some API versions return a numeric project in the full name.
        if not re.fullmatch(r'projects/\d+/locations/' + re.escape(zone) + '/nodes/' + re.escape(name), info.get('name', '')):
            raise RuntimeError('cloud TPU identity mismatch')
    return {'cloud_state': info['state'], 'observed_at': observed_at,
            'create_time': info.get('createTime'), 'workers': len(info.get('networkEndpoints', []))}


def observe_cloud(resource, run=subprocess.run):
    """No cached fallback; explicit API absence is distinct from probe failure."""
    try:
        name, zone = _checked_identity(resource)
        response = run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', name,
                        '--project=vision-mix', '--zone=' + zone, '--format=json'],
                       capture_output=True, text=True, timeout=35)
        node = f'projects/vision-mix/locations/{zone}/nodes/{name}'
        if response.returncode:
            explicit = ('(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND:' in response.stderr
                        and re.search(re.escape(node) + r'(?:[^a-zA-Z0-9-]|$)', response.stderr))
            if not explicit:
                raise RuntimeError(response.stderr[-500:] or 'cloud request failed')
            return {'cloud_state': 'NOT_FOUND', 'observed_at': time.time()}
        return _node_observation(resource, json.loads(response.stdout), time.time())
    except Exception as exc:
        return {'cloud_state': 'UNKNOWN', 'observed_at': time.time(), 'error': str(exc)[:1000]}


def zone_listing_cloud(run=subprocess.run):
    """Per-cycle observer: one `tpu-vm list` per zone instead of a describe per TPU.

    A name absent from a successful listing is NOT_FOUND, as describe reports.
    The same identity checks apply to each listed node. If a zone listing
    fails, each resource in it falls back to the exact describe probe.
    """
    import threading
    lock, listings = threading.Lock(), {}

    def listing(zone):
        with lock:
            if zone not in listings:
                response = run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'list',
                                '--project=vision-mix', '--zone=' + zone, '--format=json'],
                               capture_output=True, text=True, timeout=60)
                observed_at = time.time()
                if response.returncode:
                    listings[zone] = None
                else:
                    nodes = {str(item.get('name', '')).rsplit('/', 1)[-1]: item
                             for item in json.loads(response.stdout or '[]')}
                    listings[zone] = (nodes, observed_at)
            return listings[zone]

    def cloud(resource):
        try:
            name, zone = _checked_identity(resource)
            listed = listing(zone)
        except Exception as exc:
            return {'cloud_state': 'UNKNOWN', 'observed_at': time.time(), 'error': str(exc)[:1000]}
        if listed is None:
            return observe_cloud(resource, run)
        nodes, observed_at = listed
        if name not in nodes:
            return {'cloud_state': 'NOT_FOUND', 'observed_at': observed_at}
        try:
            return _node_observation(resource, nodes[name], observed_at)
        except Exception as exc:
            return {'cloud_state': 'UNKNOWN', 'observed_at': time.time(), 'error': str(exc)[:1000]}

    return cloud


def observe_and_record(database, resource, cloud):
    """Publish each finished VM probe immediately, not after slow adapters.

    The identity is captured before remote I/O and checked in the same DB
    transaction as the write. VM evidence does not imply a queued-resource
    observation, workload activity, or permission to launch.
    """
    identity = database.resource_observation_identity(resource['resource_id'])
    if identity is None or any(identity.get(key) != resource.get(key)
                               for key in ('tpu_name', 'project', 'zone', 'accelerator')):
        return {'cloud_state': 'UNKNOWN', 'observed_at': time.time(),
                'error': 'Resource identity changed before the cloud probe.'}
    try:
        observation = cloud(resource)
    except Exception as exc:
        observation = {'cloud_state': 'UNKNOWN', 'observed_at': time.time(),
                       'error': str(exc)[:1000]}
    if observation.get('error'):
        observation = {**observation, 'cloud_state': 'UNKNOWN'}
    accepted = database.record_resource_observation(
        resource['resource_id'], vm_state=observation['cloud_state'],
        queued_resource_state='UNKNOWN', observed_at=observation['observed_at'],
        error=observation.get('error'), expected_identity=identity)
    if not accepted and database.resource_observation_identity(resource['resource_id']) != identity:
        return {'cloud_state': 'UNKNOWN', 'observed_at': observation['observed_at'],
                'error': 'Resource identity changed during the cloud probe.'}
    return {**observation, 'resource_identity': identity}


def capability(resource, *, shared=False):
    """Validated adapters, not the registry's aspirational compatibility list."""
    if resource['experiment_id'] == 'gemma4-26b-a4b-gsm8k-sft-20260911':
        if (resource['resource_id'] == 'refresh-failed-europe-v6e32-x1-20260905-r1:0'
                and resource['tpu_name'] == 'rebecca-jobman-refresh-failed-europe-v6e32-x1-20260905-r1-1'
                and resource['zone'] == 'europe-west4-a' and resource['accelerator'] == 'v6e-32'):
            return 'gemma4-gsm8k-v6e32-europe', None
        if (resource['resource_id'] == 'olmo31-aime24-v5p16-x4-20260905-r1:2'
                and resource['tpu_name'] == 'rebecca-jobman-olmo31-aime24-v5p16-x4-20260905-r1-3'
                and resource['zone'] == 'us-east5-a' and resource['accelerator'] == 'v5p-16'):
            return 'gemma4-gsm8k-v5p16-east5', None
        return None, 'Gemma4 GSM8K SFT is fenced to the approved east5-a v5p-16 or Europe v6e-32 capacity hold.'
    if resource['experiment_id'] in {'qwen35-base-gsm8k-test-20260911',
                                     'qwen35-sft-gsm8k-test-minishards-20260912'}:
        exact = {
            'olmo3-v6e8-retry4-east5b-20260826:0',
            'olmo3-v6e8-retry4-east5b-20260826:2',
        }
        if (resource['resource_id'] in exact and resource['zone'] == 'us-east5-b'
                and resource['accelerator'] == 'v6e-8'):
            return 'qwen35-gsm8k-v6e8', None
        return None, 'Qwen35 GSM8K evaluation is fenced to the two approved east5-b v6e-8 capacity holds.'
    if resource['experiment_id'] == deepscaler_recovery.EXPERIMENT:
        return (deepscaler_recovery.ADAPTER, None) if deepscaler_recovery.compatible(resource) else (None, 'DeepScaleR resume requires East5 v6e-32 capacity for its regional checkpoint.')
    if resource['experiment_id'] in rlvr_recovery.EXPERIMENT_PLANS:
        return rlvr_recovery.capability(resource)
    if resource['experiment_id'] in sft_recovery.SPECS:
        return sft_recovery.capability(resource)
    if resource['experiment_id'] == gemma_aime24_k1.EXPERIMENT:
        if resource['zone'] == 'us-east5-b' and resource['accelerator'] == 'v6e-8':
            return gemma_aime24_k1.ADAPTER, None
        return None, 'Gemma AIME k=1 requires the validated us-east5-b v6e-8 runtime.'
    if resource['experiment_id'] == QWEN:
        if ((resource['zone'] in {'us-east5-b', 'asia-northeast1-b'} and resource['accelerator'] == 'v6e-32') or (resource['zone']=='us-east5-b' and resource['accelerator']=='v6e-8')):
            # Asia preparation remains fail-closed until the adapter has a
            # verified private HF production receipt; it never reads east5 GCS.
            return 'geo3k-east5-v6e32', None
        if resource['region'] != 'us-east5':
            return None, 'No validated full-state training adapter for this region/topology; cross-region GCS recovery remains prohibited.'
    elif resource['experiment_id'] in {s['id'] for s in inference_recovery.SPECS.values()}:
        if shared:
            try:
                shared_inference_controller.topology(resource)
                return shared_inference_controller.ADAPTER, None
            except ValueError:pass
        if resource['zone'] == 'us-east5-b' and resource['accelerator'] == 'v6e-8':
            return 'olmo-canonical-v6e8', None
        if resource['zone'] == 'us-central2-b' and resource['accelerator'] == 'v4-8':
            return 'olmo-v4-replica', None
        if resource['zone'] == 'asia-northeast1-b' and resource['accelerator'] == 'v6e-32':
            return 'olmo-asia-v6e32-replica', None
    return None, 'No validated preparation/resume adapter for this experiment and topology; capacity is preserved.'


def classify(resource, observation, runs, *, now=None, shared=False):
    now = time.time() if now is None else now
    adapter, blocker = capability(resource, shared=shared)
    row = {k: resource.get(k) for k in ('resource_id', 'tpu_name', 'experiment_id', 'zone', 'accelerator')}
    row.update(observation, adapter=adapter)
    state, reason = 'UNKNOWN', 'Fresh cloud observation is required.'
    if (observation.get('error') or observation.get('cloud_state') == 'UNKNOWN'
            or not 0 <= now - observation.get('observed_at', 0) <= MAX_AGE):
        reason = observation.get('error') or reason
    elif resource['lifecycle'] != 'ACTIVE':
        state, reason = 'COMPLETED' if resource['lifecycle'] == 'COMPLETED' else 'INACTIVE', 'No active unfinished experiment is assigned.'
    else:
        owners = [r for r in runs if r['state'] in ACTIVE and r['resource_id'] == resource['resource_id']]
        if owners:
            owner = owners[-1]
            if owner['tpu_name'] != resource['tpu_name']:
                reason = 'Previous TPU incarnation still owns this slot; positive loss fencing is required.'
            else:
                state, reason = 'OWNED', f"External claim {owner['run_id']} is reserved ({owner['state']}); not proof of healthy inference."
        elif adapter in PAUSED_REPLICA_ADAPTERS:
            state, reason = 'BLOCKED_SHARED_SHARDS', 'Replica launches paused until unfinished chunks are exclusively assigned across evaluators; existing work is preserved.'
        elif not adapter:
            state = ('BLOCKED_PRODUCTION_VALIDATION' if resource['experiment_id'] in rlvr_recovery.EXPERIMENT_PLANS
                     else 'BLOCKED_LOCALITY' if resource['experiment_id'] == QWEN and resource['region'] != 'us-east5'
                     else 'BLOCKED_ADAPTER')
            reason = blocker
        elif observation['cloud_state'] != 'READY':
            state, reason = 'WAITING_CAPACITY', 'Automatically reconsidered after the cloud API reports READY.'
        elif (not resource['capacity_hold'] or resource.get('job_status') != 'RUNNING') and not (shared and resource['resource_id'] in shared_inference_controller.ADOPTED):
            state, reason = 'WAITING_CAPACITY_HOLD', 'Wait for the capacity supervisor to hold this resource before workload launch.'
        else:
            if adapter == shared_inference_controller.ADAPTER:
                step = next(step for step, eid in shared_inference_controller.SPECS.items()
                            if eid == resource['experiment_id'])
                shard = shared_inference_controller.shard_id(step, resource['resource_id'])
            else:
                shard = {
                    'olmo-canonical-v6e8': 'seed-0',
                    'olmo-v4-replica': 'seed-0-v4-replica',
                    'olmo-asia-v6e32-replica': 'seed-0-asia-v6e32-replica',
                    'geo3k-east5-v6e32': 'geo3k-15epochs-seed0',
                    rlvr_recovery.ADAPTER: rlvr_recovery.SHARD,
                    'posttraining88k-rlvr-east5-v5p128': rlvr_recovery.SHARD,
                    rlvr_recovery.EUROPE_ADAPTER: rlvr_recovery.SHARD,
                    'posttraining98k-sft': sft_recovery.shard_for(resource['experiment_id']),
                    gemma_aime24_k1.ADAPTER: gemma_aime24_k1.SHARD,
                }[adapter]
            history = [r for r in runs if r['experiment_id'] == resource['experiment_id'] and r['shard_id'] == shard]
            if any(r['state'] in ACTIVE for r in history):
                state, reason = 'STANDBY', 'Compatible unfinished work already has an owner; no duplicate launch.'
            elif history and history[-1]['state'] == 'SUCCEEDED':
                state, reason = 'WORK_COMPLETE', 'The compatible shard has completed; no duplicate launch.'
            else:
                state, reason = 'CHECKING_PREPARATION', 'Adapter must verify live worker idleness, runtime, locality and resume artifacts before claiming.'
    row.update(autostart_state=state, reason=reason)
    return row


class ReportingInferenceAdapter(inference_recovery.Adapter):
    def __init__(self, database):
        super().__init__(database)
        self.diagnostics = []

    def probe(self, resource, step, token=None):
        try:
            result = super().probe(resource, step, token)
        except Exception as exc:
            self.diagnostics.append({'resource_id': resource['resource_id'], 'tpu_name': resource['tpu_name'],
                                     'observed_at': time.time(), 'state': 'UNKNOWN', 'reason': str(exc)[:1000]})
            raise
        if token is None:
            compatible = self.compatible(step, result)
            self.diagnostics.append({'resource_id': resource['resource_id'],
                'tpu_name': resource['tpu_name'], 'observed_at': time.time(),
                'state': 'ELIGIBLE' if compatible else 'BLOCKED_PREPARATION',
                'reason': 'Fresh idle target and matching retained runtime.' if compatible else
                          result.get('detail', 'Worker occupied, unprepared, or runtime fingerprint mismatch.')})
        return result

    def launch(self, resource, step, run):
        result = super().launch(resource, step, run)
        self.diagnostics.append({'resource_id': resource['resource_id'], 'tpu_name': resource['tpu_name'],
                                 'observed_at': time.time(), 'state': 'LAUNCH_REQUESTED',
                                 'run_id': run['run_id'], 'reason': 'Fenced canonical recovery launch issued.'})
        return result


def execute_adapters(operations):
    """Independent adapters share only transactional claims, not worker state."""
    def execute(item):
        name, operation = item
        try:
            rows = operation()
            # Some adapters (deepscaler_recovery) return one status receipt dict
            # rather than a list of per-resource rows; iterating a dict yields keys.
            if isinstance(rows, dict):
                rows = [rows]
            return {'adapter': name, 'state': 'OK', 'observed_at': time.time(), 'diagnostics': rows}
        except Exception as exc:
            return {'adapter': name, 'state': 'ERROR', 'observed_at': time.time(), 'error': str(exc)[:1500]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(execute, operations))


def run_adapters(database, launch):
    import board_assignment_dispatch
    def canonical():
        adapter = ReportingInferenceAdapter(database)
        inference_recovery.tick(database, adapter, adopt_only=not launch)
        return adapter.diagnostics
    shared=shared_inference_controller.enabled(database)
    transition=shared_inference_controller.transitioning(database)
    # Shared-worker observation can positively retire an old claim on a TPU
    # that has since been reassigned to SFT.  Finish that observation phase
    # before SFT snapshots global owners, otherwise a safely confirmed LOST
    # claim needlessly blocks the replacement launch until the next cycle.
    completed = execute_adapters([
        (shared_inference_controller.ADAPTER,
         lambda: shared_inference_controller.tick(database, launch=False))
    ]) if shared else []
    # Serialized after inference observation and before training claims. Do not
    # overlap handoff decisions with independent adapter launches.
    completed.extend(execute_adapters([
        ('board-assignments', lambda: board_assignment_dispatch.tick(database, launch=launch))
    ]))
    completed.extend(execute_adapters([
        ('olmo-v6e64-partitions', lambda: olmo_v6e64_partitions.tick(database,launch=launch))
    ]))
    completed.extend(execute_adapters([
        ('training-priority', lambda: training_takeover.tick(database, launch=launch))
    ]))
    completed.extend(execute_adapters([
        ('auto-assignments', lambda: auto_assignment.tick(database, launch=launch))
    ]))
    operations = [] if shared or transition else [('olmo-canonical-v6e8', canonical)]
    # Only refill inference after recovery has reserved any required idle
    # capacity. Otherwise inference could consume it before the priority pass.
    if shared and launch:
        operations.append((shared_inference_controller.ADAPTER,
                           lambda: shared_inference_controller.tick(database, launch=True)))
    operations.append((deepscaler_recovery.ADAPTER, lambda: deepscaler_recovery.tick(database, launch=launch)))
    operations.append((rlvr_recovery.ADAPTER, lambda: rlvr_recovery.tick(database, launch=launch)))
    operations.append((rlvr_recovery.EUROPE_ADAPTER, lambda: rlvr_recovery.tick(
        database, launch=launch, experiment_id=rlvr_recovery.EUROPE_EXPERIMENT)))
    for eid in rlvr_recovery.EXPERIMENT_PLANS:
        if eid not in {rlvr_recovery.EXPERIMENT, rlvr_recovery.EUROPE_EXPERIMENT}:
            operations.append((eid, lambda eid=eid: rlvr_recovery.tick(
                database, launch=launch, experiment_id=eid)))
    operations.append(('posttraining98k-sft', lambda: sft_recovery.tick(database, launch=launch)))
    operations.append((gemma_aime24_k1.ADAPTER,
                       lambda: gemma_aime24_k1.tick(database, launch=launch)))
    for name, path in [('olmo-v4-replica', HERE/'v4_recovery.py'),
                       ('geo3k-east5-v6e32', HERE/'geo3k-east5-v6e32/recovery.py'),
                       ('olmo-asia-v6e32-replica', HERE/'asia_recovery.py')]:
        if (shared or transition) and name in PAUSED_REPLICA_ADAPTERS:continue
        try:
            spec = importlib.util.spec_from_file_location('fleet_adapter_' + path.parent.name + '_' + path.stem, path)
            module = importlib.util.module_from_spec(spec)
            # Import serially before launching threads: Python's module path
            # is global. Runtime adapter work is then independent.
            sys.path.insert(0, str(path.parent))
            try:
                spec.loader.exec_module(module)
            finally:
                sys.path.remove(str(path.parent))
            operations.append((name, lambda module=module, name=name:
                               module.tick(database, launch=launch and name not in PAUSED_REPLICA_ADAPTERS)))
        except Exception as exc:
            def failed(message=str(exc)):
                raise RuntimeError(message)
            operations.append((name, failed))
    return completed + execute_adapters(operations)


def publish(database, report):
    path = inference_worker.local(database.root/'fleet-dispatch.json')
    temporary = path.with_suffix('.json.tmp')
    with temporary.open('w') as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def cycle(database, *, launch=False, dry_run=False, cloud=observe_cloud, adapters=run_adapters):
    started = time.time()
    snapshot = build_snapshot(database, load_registry(database.root/'control-board.yaml'))
    resources = assigned_inventory(snapshot, assignments=effective_assignments(database))
    if cloud is observe_cloud:
        cloud = zone_listing_cloud()
    # Bulk capacity inventory must not delay positive workload observations.
    # Original probe timestamps remain authoritative even if a phase is slow.
    with ThreadPoolExecutor(max_workers=6 if dry_run else 7) as pool:
        workload = None if dry_run else pool.submit(adapters, database, launch)
        pending = [pool.submit(observe_and_record, database, resource, cloud) for resource in resources]
        observations = [future.result() for future in pending]
        actions = [] if workload is None else workload.result()
    before = {r['resource_id']: (r, obs) for r, obs in zip(resources, observations)}
    current = build_snapshot(database, load_registry(database.root/'control-board.yaml'))
    resources = assigned_inventory(current, assignments=effective_assignments(database))
    observations = []
    for resource in resources:
        old, obs = before.get(resource['resource_id'], ({}, {}))
        identity = ('tpu_name', 'experiment_id', 'zone', 'project', 'accelerator')
        if (any(old.get(key) != resource.get(key) for key in identity)
                or (obs.get('resource_identity') is not None
                    and obs['resource_identity'] != database.resource_observation_identity(resource['resource_id']))):
            obs = {'cloud_state': 'UNKNOWN', 'observed_at': time.time(),
                   'error': 'Assignment or TPU identity changed during the cycle; fresh probe required.'}
        observations.append(obs)
    runs = ExternalRuns(database).rows()
    rows = [classify(r, obs, runs, shared=shared_inference_controller.enabled(database)) for r, obs in zip(resources, observations)]
    by_id = {r['resource_id']: r for r in rows}
    for action in actions:
        if not 0 <= time.time() - action.get('observed_at', 0) <= MAX_AGE:
            continue
        for diagnostic in action.get('diagnostics', []):
            row = by_id.get(diagnostic.get('resource_id'))
            if not row or row['adapter'] != action['adapter']:
                continue
            seen = diagnostic.get('observed_at')
            if (diagnostic.get('tpu_name') != row['tpu_name']
                    or type(seen) not in (float, int)
                    or not 0 <= time.time() - seen <= MAX_AGE):
                continue
            # Do not let an adapter's old-node/error report override unknown
            # cloud identity, a busy claim, completion, or capacity absence.
            if row['autostart_state'] != 'CHECKING_PREPARATION':
                continue
            state = diagnostic.get('status', diagnostic.get('state'))
            if state and (state.startswith('BLOCKED') or state in {'UNKNOWN', 'ELIGIBLE'}):
                row.update(autostart_state=state, reason=diagnostic.get('reason', state),
                           observed_at=min(row['observed_at'], diagnostic['observed_at']))
    # Diagnostic records only. Launch authorization never reads this file.
    report = {'schema_version': 1, 'observed_at': time.time(),
              'started_at': started, 'duration_seconds': time.time() - started,
              'mode': 'dry-run' if dry_run else 'enabled' if launch else 'observe-only',
              'resources': rows, 'adapters': actions,
              'errors': [a['adapter'] + ': ' + a['error'] for a in actions if a['state'] == 'ERROR']}
    publish(database, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', action='store_true', help='Enable fenced launches by validated adapters')
    parser.add_argument('--dry-run', action='store_true', help='Read cloud inventory only; no workload probes, claims or launches')
    args = parser.parse_args()
    if args.launch and args.dry_run:
        parser.error('--launch and --dry-run are mutually exclusive')
    database = Database()
    with inference_worker.local(database.root/'external-inference-controller.lock').open('a') as held:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({'state': 'LOCKED', 'reason': 'Another controller cycle is active.'}))
            return
        report = cycle(database, launch=args.launch, dry_run=args.dry_run)
    from collections import Counter
    print(json.dumps({'mode': report['mode'], 'resources': len(report['resources']),
                      'duration_seconds': round(report['duration_seconds'], 1),
                      'states': dict(Counter(r['autostart_state'] for r in report['resources'])),
                      'errors': report['errors']}))


if __name__ == '__main__':
    main()
