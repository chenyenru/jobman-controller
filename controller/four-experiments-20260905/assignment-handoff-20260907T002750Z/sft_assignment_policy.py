"""Authoritative resource handoff for PostTraining9.8k SFT.

This small policy is intentionally separate from the operator-edited board so
an old editor buffer cannot make a reassigned TPU eligible for legacy
inference.  Runtime adapters still require fresh Jobman, cloud, and worker
identity checks before claiming or launching anything.
"""

OLMO_EXPERIMENT = "olmo3-base-posttraining98k-sft-20260906"
GEMMA_EXPERIMENT = "gemma3-1b-pt-posttraining98k-sft-20260906"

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
    "olmo3-base-aime24-v5p8-x2-east5a-20260905-r1:0": GEMMA_EXPERIMENT,
    "olmo3-base-aime24-v5p8-x2-east5a-20260905-r1:1": GEMMA_EXPERIMENT,
    "olmo3-v6e8-retry4-east5b-20260826:0": GEMMA_EXPERIMENT,
    "refresh-extra-east5b-v6e8-x2-20260905-r1:0": GEMMA_EXPERIMENT,
    "refresh-extra-east5b-v6e8-x2-20260905-r1:1": GEMMA_EXPERIMENT,
    "suspended-refresh-east5b-v6e8-x3-20260905-r1:1": GEMMA_EXPERIMENT,
    "suspended-refresh-east5b-v6e8-x3-20260905-r1:2": GEMMA_EXPERIMENT,
}

REASSIGNED_RESOURCES = frozenset(RESOURCE_ASSIGNMENTS)
