"""Exact physical transport for SFT staging; no allocation or bootstrap.

A caller must supply an exclusive current claim. This does not certify idleness,
stage credentials, or authorize dispatch. The legacy controller is unchanged.
"""
import ipaddress
import json
import re
import subprocess
from pathlib import Path

EXPERIMENT = 'gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916'
ACTIVE = {'LAUNCHING', 'RUNNING', 'UNKNOWN'}


def bind(claim, identity, node, runs, aliases, worker):
    if type(worker) is not int or not 0 <= worker < 4:raise ValueError("Exact worker index required")
    if (claim.get('experiment_id') != EXPERIMENT or claim.get('state') not in ACTIVE
            or identity.get('project') != 'vision-mix'
            or identity.get('zone') != 'europe-west4-a'
            or identity.get('accelerator') != 'v6e-16'
            or claim.get('tpu_name') != identity.get('tpu_name')
            or not re.fullmatch(r'[0-9a-f]{32}', claim.get('run_id', ''))):
        raise ValueError('Not an authorized exact synthetic-CoT SFT claim')
    conflicts = [r for r in runs if r.get('state') in ACTIVE and
                 (r.get('resource_id') == claim['resource_id'] or r.get('experiment_id') == EXPERIMENT)]
    if len(conflicts) != 1 or conflicts[0]['run_id'] != claim['run_id']:
        raise ValueError('Exclusive logical/physical claim required')
    if (node.get('name') != 'projects/vision-mix/locations/europe-west4-a/nodes/' + identity['tpu_name']
            or node.get('state') != 'READY' or node.get('health') != 'HEALTHY'
            or node.get('acceleratorType') != 'v6e-16'
            or not re.fullmatch(r'[1-9][0-9]*', str(node.get('id', '')))
            or not node.get('createTime') or len(node.get('networkEndpoints', [])) != 4):
        raise ValueError('Exact healthy eight-worker v6e-16 required')
    prefix = 'tpu.' + str(node['id']) + '-' + str(worker)
    if len(aliases) != 4 or not re.fullmatch(re.escape(prefix) + r'(?:-[A-Za-z0-9+/=]{6})?', aliases[worker]):
        raise ValueError('Existing SSH alias is not bound to this immutable node')
    endpoint = node['networkEndpoints'][worker]
    address = endpoint.get('accessConfig', {}).get('externalIp') or endpoint['ipAddress']
    ipaddress.ip_address(address)
    return {'run_id': claim['run_id'], 'resource_id': claim['resource_id'],
            'identity': identity, 'node_id': str(node['id']), 'created_at': node['createTime'],
            'endpoints': node['networkEndpoints'], 'alias': aliases[worker], 'address': address}


class Transport:
    def __init__(self, binding, check_current, *, runner=subprocess.run):
        self.binding = binding
        self.check_current = check_current
        self.runner = runner

    def ssh(self, command, *, input=None, timeout=180):
        if type(timeout) not in (int, float) or not 0 < timeout <= 600:
            raise ValueError('Transport timeout must be bounded to 600 seconds')
        # Callback must re-read fenced claim, node and trust through bind().
        if self.check_current() != self.binding:
            raise ValueError('Physical node, endpoint, trust or claim changed')
        host = ['ssh', '-i', '/home/rebecca/.ssh/google_compute_engine',
                '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                '-o', 'UpdateHostKeys=no', '-o', 'IdentitiesOnly=yes',
                '-o', 'UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts',
                '-o', 'HostKeyAlias=' + self.binding['alias'], '-o', 'ConnectTimeout=20',
                '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
                'rebecca@' + self.binding['address']]
        result = self.runner(host + [command], input=input, text=True,
                             capture_output=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError('SFT SSH failed with exit ' + str(result.returncode))
        if self.check_current() != self.binding:
            raise ValueError('Identity changed during transport; inspect before retry')
        return result.stdout


def for_claim(run_id, worker, *, database=None, reader=None):
    """Bind to a claim already allocated by the workload controller; never claim."""
    import sys
    from jobman.database import Database
    from jobman.external import ExternalRuns
    from jobman.board_probe import _known_host_aliases
    sys.path.insert(0, '/home/rebecca/controller/four-experiments-20260905')
    from board_cloud_reader import ExactTpuReader
    db = database if database is not None else Database()
    cloud = reader if reader is not None else ExactTpuReader()

    def current():
        runs = ExternalRuns(db).rows()
        found = [row for row in runs if row['run_id'] == run_id]
        if len(found) != 1:
            raise ValueError('Existing SFT claim not found')
        claim = found[0]
        with db.transaction() as connection:
            shard = connection.execute(
                'SELECT current_claim_token FROM experiment_shards WHERE experiment_id=? AND shard_id=?',
                (EXPERIMENT, claim['shard_id'])).fetchone()
            if not shard or shard['current_claim_token'] != claim['claim_token']:
                raise ValueError('SFT claim fenced')
            job = connection.execute(
                "SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','CANCELLED','BLOCKED','ARCHIVED')",
                (claim['resource_id'],)).fetchone()
            if job:
                raise ValueError('Jobman workload owns this resource')
        identity = db.resource_observation_identity(claim['resource_id'])
        if not identity:
            raise ValueError('Current physical resource identity missing')
        node = cloud.describe(identity)
        aliases = _known_host_aliases(node, 4, Path('/home/rebecca/.ssh/google_compute_known_hosts'))
        if db.resource_observation_identity(claim['resource_id']) != identity:
            raise ValueError('Resource replaced during transport binding')
        return bind(claim, identity, node, runs, aliases, worker)

    return Transport(current(), current)
