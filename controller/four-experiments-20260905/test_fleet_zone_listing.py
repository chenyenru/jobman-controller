import json
from types import SimpleNamespace

import fleet_dispatch as fleet
from test_fleet_dispatch import resource


def runner(nodes, *, fail=False, describe=None):
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        if command[4] == 'describe':
            return describe(command)
        assert command[4] == 'list'
        if fail:
            return SimpleNamespace(returncode=1, stdout='', stderr='PERMISSION_DENIED')
        return SimpleNamespace(returncode=0, stdout=json.dumps(nodes), stderr='')

    return run, calls


NODE = {'name': 'projects/vision-mix/locations/us-east5-b/nodes/rebecca-test', 'state': 'READY',
        'acceleratorType': 'v6e-8', 'createTime': 't0', 'networkEndpoints': [{}, {}]}


def test_one_listing_per_zone_and_same_observation_fields():
    run, calls = runner([NODE])
    cloud = fleet.zone_listing_cloud(run)
    obs = cloud(resource())
    gone = cloud(resource(resource_id='q:1', tpu_name='rebecca-gone'))
    assert len(calls) == 1
    assert (obs['cloud_state'], obs['create_time'], obs['workers']) == ('READY', 't0', 2)
    assert gone['cloud_state'] == 'NOT_FOUND' and 'error' not in gone


def test_listing_applies_identity_checks():
    run, _ = runner([dict(NODE, acceleratorType='v6e-16')])
    obs = fleet.zone_listing_cloud(run)(resource())
    assert obs['cloud_state'] == 'UNKNOWN' and 'accelerator' in obs['error']


def test_failed_listing_falls_back_to_exact_describe():
    run, calls = runner([], fail=True, describe=lambda c: SimpleNamespace(returncode=0, stdout=json.dumps(NODE), stderr=''))
    obs = fleet.zone_listing_cloud(run)(resource())
    assert obs['cloud_state'] == 'READY'
    assert [c[4] for c in calls] == ['list', 'describe']
