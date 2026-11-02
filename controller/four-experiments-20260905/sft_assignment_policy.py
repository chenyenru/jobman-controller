"""Authoritative resource handoff for PostTraining9.8k SFT.

This small policy is intentionally separate from the operator-edited board so
an old editor buffer cannot make a reassigned TPU eligible for legacy
inference.  Runtime adapters still require fresh Jobman, cloud, and worker
identity checks before claiming or launching anything.
"""

OLMO_EXPERIMENT = "olmo3-base-posttraining98k-sft-20260906"
GEMMA_EXPERIMENT = "gemma3-1b-pt-posttraining98k-sft-20260906"
GEMMA_IT_EXPERIMENT = "gemma3-1b-it-posttraining98k-smallbatch-sft-20260907"

RESOURCE_ASSIGNMENTS = {
    "refresh-extra-east5b-v6e32-x2-20260905-r1:1": OLMO_EXPERIMENT,
    "refresh-failed-europe-v6e32-x1-20260905-r1:0": OLMO_EXPERIMENT,
    "suspended-refresh-asia-v6e32-x6-20260905-r1:0": OLMO_EXPERIMENT,
    "suspended-refresh-east5b-v6e32-x3-20260905-r1:1": OLMO_EXPERIMENT,
    "suspended-refresh-asia-v6e32-x6-20260905-r1:2": OLMO_EXPERIMENT,
    "suspended-refresh-asia-v6e32-x6-20260905-r1:3": OLMO_EXPERIMENT,
    "refresh-extra-east5b-v6e32-x2-20260905-r1:0": OLMO_EXPERIMENT,
    "suspended-refresh-asia-v6e32-x6-20260905-r1:1": OLMO_EXPERIMENT,
    "suspended-refresh-east5b-v6e32-x3-20260905-r1:2": OLMO_EXPERIMENT,
    "suspended-refresh-asia-v6e32-x6-20260905-r1:4": OLMO_EXPERIMENT,
    "suspended-refresh-asia-v6e32-x6-20260905-r1:5": OLMO_EXPERIMENT,
}

# Completed Gemma resources reassigned by user request, 2026-09-07.
# Geo3K v6e-8 remains standby until its full-state recovery adapter is validated.
RESOURCE_ASSIGNMENTS.update({
    # Explicit user-authorized RLVR topology port, 2026-09-07. Only this slice;
    # no inference compatibility expansion or duplicate training allocation.
    'suspended-refresh-east5a-v5p128-x2-20260905-r1:0': 'posttraining88k-rlvr-grpo-20260905',
    'olmo3-v6e8-retry4-east5b-20260826:0': 'qwen3vl-2b-grpo-20260904',
    'refresh-extra-east5b-v6e8-x2-20260905-r1:0': 'qwen3vl-2b-grpo-20260904',
    'refresh-extra-east5b-v6e8-x2-20260905-r1:1': 'qwen3vl-2b-grpo-20260904',
    'suspended-refresh-east5b-v6e8-x3-20260905-r1:1': 'qwen3vl-2b-grpo-20260904',
    'suspended-refresh-east5b-v6e8-x3-20260905-r1:2': 'qwen3vl-2b-grpo-20260904',
    # Slot 2 has no active external-run owner and now has the required launch-disk
    # reserve. The SFT adapter still requires a fresh READY node, capacity hold,
    # sufficient disk, and idle TPU devices.
    'olmo3-v6e8-retry4-east5b-20260826:2': GEMMA_IT_EXPERIMENT,
})
# User allocation, 2026-09-07: every configured v6e-32 slot is for OLMo SFT.
# This reserves eligibility only; normal all-worker idleness and full-state
# recovery gates still apply, and only one logical SFT attempt may run.
SFT_V6E32_RESOURCES = frozenset({
    'asia-northeast1-v6e-32-machine:0',
    'asia-northeast1-v6e-32-machine:1',
    'east5-v6e32-manual-holds:0',
    'east5-v6e32-manual-holds:1',
    'europe-west4-v6e-32-machine:0',
    'europe-west4-v6e-32-machine:1',
    'refresh-extra-east5b-v6e32-x2-20260905-r1:0',
    'refresh-extra-east5b-v6e32-x2-20260905-r1:1',
    'refresh-failed-east5b-v6e32-x2-20260905-r1:0',
    'refresh-failed-east5b-v6e32-x2-20260905-r1:1',
    'refresh-failed-europe-v6e32-x1-20260905-r1:0',
    'suspended-refresh-asia-v6e32-x6-20260905-r1:0',
    'suspended-refresh-asia-v6e32-x6-20260905-r1:1',
    'suspended-refresh-asia-v6e32-x6-20260905-r1:2',
    'suspended-refresh-asia-v6e32-x6-20260905-r1:3',
    'suspended-refresh-asia-v6e32-x6-20260905-r1:4',
    'suspended-refresh-asia-v6e32-x6-20260905-r1:5',
    'suspended-refresh-east5b-v6e32-x3-20260905-r1:0',
    'suspended-refresh-east5b-v6e32-x3-20260905-r1:1',
    'suspended-refresh-east5b-v6e32-x3-20260905-r1:2',
    'us-east5-v6e-32-machine:0',
    'us-east5-v6e-32-machine:1',
    'v6e32-extra3-us-east5b-20260904:0',
    'v6e32-extra3-us-east5b-20260904:1',
    'v6e32-extra3-us-east5b-20260904:2',
    'v6e32-extra4-asia-northeast1b-20260904:0',
    'v6e32-extra4-asia-northeast1b-20260904:1',
    'v6e32-extra4-asia-northeast1b-20260904:2',
    'v6e32-extra4-asia-northeast1b-20260904:3',
})
RESOURCE_ASSIGNMENTS.update({rid: OLMO_EXPERIMENT for rid in SFT_V6E32_RESOURCES})

# Latest user priority: OLMo 3 Base RLVR gets its supported placements first.
# Keep the remaining pool available to SFT; do not invent regional RLVR ports.
RLVR_PRIORITY_ASSIGNMENTS = {
    'refresh-failed-europe-v6e32-x1-20260905-r1:0':
        'olmo3-base-posttraining98k-rlvr-europe-v6e32-20260907',
    'suspended-refresh-east5a-v5p128-x2-20260905-r1:0':
        'posttraining88k-rlvr-grpo-20260905',
}
# User-selected canonical v6e-32 RLVR placement, 2026-09-08.
RLVR_PRIORITY_ASSIGNMENTS['suspended-refresh-east5b-v6e32-x3-20260905-r1:0'] = 'posttraining88k-rlvr-grpo-20260905'
# User-authorized Geo3K replica handoff, 2026-09-11; OLMo work remains paused.
RLVR_PRIORITY_ASSIGNMENTS['suspended-refresh-east5a-v5p128-x2-20260905-r1:0'] = 'qwen3vl-2b-grpo-20260904'
RESOURCE_ASSIGNMENTS.update(RLVR_PRIORITY_ASSIGNMENTS)

RESOURCE_ASSIGNMENTS['olmo3-v6e8-refresh6-west4a-20260826:4'] = 'gemma3-1b-pt-posttraining98k-batch16-sft-20260907'

RESOURCE_ASSIGNMENTS['suspended-refresh-east5b-v6e64-x1-20260905-r1:0'] = OLMO_EXPERIMENT

REASSIGNED_RESOURCES = frozenset(RESOURCE_ASSIGNMENTS)


def effective_assignments(database):
    """Apply identity-bound scheduler handoffs, never stale node aliases."""
    import json
    result = dict(RESOURCE_ASSIGNMENTS)
    latest = {}
    for name in ('training-takeover-assignments.json', 'board-resource-assignments.json'):
        path = database.root / name
        if path.is_file():
            for rid, entry in json.loads(path.read_text()).items():
                if (database.resource_observation_identity(rid) == entry['identity']
                        and entry.get('observed_at', 0) >= latest.get(rid, -1)):
                    result[rid] = entry['experiment_id']
                    latest[rid] = entry.get('observed_at', 0)
    # Preserve historical pool precedence until a slot has an automatic handoff.
    resolved_handoffs = dict(result)
    result.update({rid: OLMO_EXPERIMENT for rid in SFT_V6E32_RESOURCES})
    result.update(RLVR_PRIORITY_ASSIGNMENTS)
    # Coverage-first transfers supersede historical pool eligibility. A newer
    # manual or recovery handoff wins, and a replaced TPU drops the override.
    path = database.root / 'auto-resource-assignments.json'
    if path.is_file():
        for rid, entry in json.loads(path.read_text()).items():
            priority = RLVR_PRIORITY_ASSIGNMENTS.get(rid)
            priority_state = database.experiment_states().get(priority) if priority else None
            if ((not priority or (priority_state is not None and priority_state['lifecycle'] == 'COMPLETED'))
                    and entry.get('identity') is not None
                    and database.resource_observation_identity(rid) == entry['identity']):
                result[rid] = (entry['experiment_id']
                               if entry.get('observed_at', 0) > latest.get(rid, -1)
                               else resolved_handoffs[rid])
    # Explicit replica requests supersede historical SFT pool defaults only
    # after the dispatcher has committed an identity-bound idle handoff.
    for rid, eid in resolved_handoffs.items():
        if eid.startswith('olmo3-rlvr-replica-20260908-') and rid in latest:
            result[rid] = eid
    # Explicit user-selected Gemma4 Europe placement supersedes the older
    # paused RLVR priority only for this immutable TPU identity.
    rid = 'refresh-failed-europe-v6e32-x1-20260905-r1:0'
    path = database.root / 'board-resource-assignments.json'
    if path.is_file():
        entry = json.loads(path.read_text()).get(rid, {})
        if (entry.get('experiment_id') == 'gemma4-26b-a4b-gsm8k-sft-20260911'
                and database.resource_observation_identity(rid) == entry.get('identity')):
            result[rid] = entry['experiment_id']
    return result
