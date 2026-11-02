# Queue recovery — 2026-09-14

Scope: current provisioning/error capacity slots; historical absent queues and completed/cancelled workloads excluded. No training launch, checkpoint transfer, or topology change was performed.

## Results

| Slot | Result | TPU / blocker |
|---|---|---|
| us-east5-v6e-8-machine:3 | requested | rebecca-us-east5-b-v6e8-machine-14 |
| olmo3-v6e8-retry4-east5b-20260826:0 | requested | rebecca-us-east5-b-v6e8-machine-13 |
| qwen3vl-visualprobe-v4x5-track-20260902:0 | blocked | Queued-resource count quota exhausted |
| qwen3vl-visualprobe-v4x5-track-20260902:3 | blocked | Queued-resource count quota exhausted |
| suspended-refresh-east5b-v6e8-x3-20260905-r1:0 | blocked | Queued-resource count quota exhausted |
| suspended-refresh-east5b-v6e8-x3-20260905-r1:1 | blocked | Queued-resource count quota exhausted |
| suspended-refresh-east5b-v6e8-x3-20260905-r1:2 | blocked | Queued-resource count quota exhausted |
| suspended-refresh-central2-v4-x4-20260905-r1:1 | blocked | Queued-resource count quota exhausted |
| suspended-refresh-central2-v4-x4-20260905-r1:2 | blocked | Queued-resource count quota exhausted |
| suspended-refresh-east5a-v5p128-x2-20260905-r1:0 | blocked | v5p preemptible quota exhausted (1536 in us-east5-a) |
| suspended-refresh-east5b-v6e32-x3-20260905-r1:0 | blocked | Queued-resource count quota exhausted |
| suspended-refresh-east5b-v6e32-x3-20260905-r1:1 | blocked | Queued-resource count quota exhausted |
| suspended-refresh-east5b-v6e32-x3-20260905-r1:2 | blocked | Queued-resource count quota exhausted |
| refresh-extra-east5b-v6e8-x2-20260905-r1:0 | blocked | Queued-resource count quota exhausted |
| refresh-extra-east5b-v6e8-x2-20260905-r1:1 | blocked | Queued-resource count quota exhausted |
| refresh-extra-east5b-v6e32-x2-20260905-r1:0 | blocked | Queued-resource count quota exhausted |
| refresh-extra-east5b-v6e32-x2-20260905-r1:1 | blocked | Queued-resource count quota exhausted |
| refresh-failed-east5b-v6e32-x2-20260905-r1:0 | blocked | Queued-resource count quota exhausted |
| olmo3-rlvr-extra-europe-v6e32-20260907:0 | blocked | v6e preemptible quota exhausted (64 in europe-west4 / europe-west4-a) |
| q3vl-chartqa-v4x5-hold-c2-0901-r4:0 | requested | rebecca-us-central2-b-v48-machine-10-r0914-db1911 |
| q3vl-chartqa-v4x5-hold-c2-0901-r4:4 | requested | rebecca-us-central2-b-v48-machine-13-r0914-92ebfe |
| olmo31-aime24-v5p16-x4-20260905-r1:3 | requested | rebecca-us-east5-a-v5p16-machine-1-r0914-8b0be6 |
| suspended-refresh-central2-v4-x4-20260905-r1:3 | requested | rebecca-us-central2-b-v48-machine-15-r0914-4151bf |
| europe-west4-a-v6e8-extra2-20260913:0 | requested | rebecca-europe-west4-a-v6e8-machine-1-r0914-eeac71 |
| europe-west4-a-v6e8-extra2-20260913:1 | requested | rebecca-europe-west4-a-v6e8-machine-2-r0914-cd6a6f |

A duplicate local reference to rebecca-us-east5-b-v6e32-machine-12 was treated as one cloud identity. Quota-blocked entries are recorded here; this recovery helper does not automatically retry them.

Raw evidence: results.jsonl, terminal-results.jsonl, inspection.json, verification.json.
