# Fleet autostart and recovery

Current inference override: `PAUSED_REPLICA_ADAPTERS` prevents new full-run
v4 and Asia replica launches while converting to the user's requested shared
unfinished-chunk ownership protocol. These adapters remain observation-only;
existing work and completed artifacts are preserved. Unowned replica capacity
reports `BLOCKED_SHARED_SHARDS`. Qwen and canonical recovery are unaffected.

The controller checks all resources assigned to the four retained experiments.
It never requests, deletes, stops, or resizes a TPU. The capacity queues retain
their existing responsibilities. A capacity hold is not an inference process.

## Safety and dispatch

Each cycle runs independent workload adapters and fresh TPU API inventory
concurrently, followed by a 30-second pause. The current assignment identity
is rechecked before publication; slow probes retain their original timestamps.
API or SSH errors remain UNKNOWN, never
proof of loss or idleness. A changed TPU name must not release the previous
node's claim: the previous identity is explicitly probed. Two positive absence
observations at least 30 seconds apart and at least 10 minutes after launch are
required before a lost claim releases its shard.

Eligible targets require a RUNNING capacity hold, a new READY observation,
positive device/lock-idle probes, compatible runtime and checkpoint identity,
and an atomic external shard/resource claim before launch. Launch authorization
is bounded and uncertainty holds the claim. No launch occurs merely because a
cached status file says READY. Existing inference, training and unrelated
processes are preserved. There is only one owner of each logical shard. Surplus idle TPUs can serve
other compatible unfinished experiments through the allocation pass below.

## Coverage

| Work | Automatic recovery targets | Remaining limits |
| --- | --- | --- |
| OLMo20/40 shared unfinished chunks after cutover | Assigned us-east5-b v6e-8, us-central2-b v4-8, asia-northeast1-b v6e-32 | Pinned regional runtime, original protocol, exact worker identity, and exclusive controller chunk claim required |
| OLMo20/40 metric finalization | Designated canonical East5 TPU | Waits for fresh idleness and all 480 durable chunks; replay never generates missing predictions |
| Qwen Geo3K full-state training | Assigned us-east5-b and asia-northeast1-b v6e-32 | One global production owner; Asia requires a verified private HF optimizer receipt, then guarded 8-host preparation |
| OLMo80 | None | Already complete; not relaunched |
| Other shapes/regions | Explicit BLOCKED_ADAPTER or BLOCKED_LOCALITY | Registry compatibility alone does not validate runtime/topology or authorize private checkpoint movement |

Before the journaled shared cutover, existing evaluators continue and new
full-evaluation replica launches are gated. After cutover, canonical and helper
workers use one deduplicated logical chunk pool. Legacy outputs preserve their
original producer provenance; new chunks use `shared-chunk-seed-v1`. Counts
are never combined by adding independent full-evaluation replica totals.

Qwen full-state recovery uses its approved private us-east5 bucket only on
us-east5 compute. The user has explicitly requested migration of full optimizer
state through private Hugging Face storage. The exact private repository
`dureduck/qwen3vl-2b-geo3k-full-state-20260905` has explicit destination approval;
publication completed at 21:41 UTC with verified commit
`d9d13ec7cca8f3e932c98f27d7a5c7717f9703bd` and the durable controller receipt.
This removes the publication blocker, not capacity/runtime checks.
Subsequent HF-restored training checkpoints publish directly to HF,
not to a foreign GCS bucket. Unknown/missing full state blocks recovery; it
never uses validation state or restarts from pretrained weights after loss.
Public pinned model downloads remain region-independent. Any initial GCS read
for the explicitly authorized HF transfer occurs on verified source-region
compute. Asia never downloads the east5 GCS object. Prediction retention and
runtime transfers use verified local disks over SSH/SCP.

See `ASIA-SPLIT.md` for the six Asia slot assignments. Generic capacity holds
remain recognized when their historical experiment links differ from the
current slot assignment; a hold's RUNNING status is still not workload proof.

Cloud inventory/heartbeat/dispatch status uses no GCS operations. Durable
training checkpoints use deterministic immutable archive/receipt names; exact
receipt metadata reads replace prefix discovery. Small resumable prediction
chunks remain immutable on controller local disk. This preserves Spot recovery
without recurring bucket listings or fine-grained cloud writes.

## Commands

```bash
jobman board status
jobman board where olmo3-posttraining8k-step20-aime2022-2025-seed0-20260905
jobman board status --json
systemctl --user status jobman-fleet-dispatch.timer
journalctl --user -u jobman-fleet-dispatch.service -n 30 --no-pager
```

Per-resource fields include autostart_state, reason, adapter and observation
freshness. The local fleet-dispatch.json report is atomically replaced after
each cycle. Both report and per-resource observations expire after 300 seconds;
expired/mismatched/invalid reports display UNKNOWN, not current eligibility.
Autostart OWNED means a claim exists, not that inference is demonstrably healthy.
Use the external run/workload freshness and progress alongside it.

Read-only cloud inventory, without worker actions or claims:

```bash
/home/rebecca/.venvs/jobman-v4/bin/python /home/rebecca/controller/four-experiments-20260905/fleet_dispatch.py --dry-run
```

The fleet service uses the same external-inference-controller.lock as the old
canonical recovery service. When enabling it, disable the superseded
jobman-inference-recovery.timer, jobman-v4-replicas-observe.timer and
jobman-geo3k-east5-observe.timer, and let any running observation cycles finish.
Do not stop TPU workloads. The fleet owns their observation and recovery after
the handover; old hardcoded observers must not overwrite replacement status.

## Automatic surplus allocation

After explicit assignments and checkpoint-backed training recovery, and before
normal adapter launches, `auto_assignment` gives experiments with zero usable
resources priority over extra idle allocations held by training or inference.
A donor keeps at least one usable placement. Matching considers all compatible
resource/experiment pairs, so a flexible recipient cannot consume the only
hardware available to a more constrained recipient. Stale or unavailable
capacity does not hide a waiting experiment's demand.

Transfers require an active recipient, registered region/topology compatibility,
a validated dynamic-routing/idle-proof adapter, a RUNNING capacity hold with
no conflicting job role, a new exact READY observation, and positive all-worker
idleness. Native jobs and active/launching/unknown external owners are protected.
This pass moves idle surplus; occupied inference takeover remains the separate
checkpoint-backed training recovery protocol. Pending manual requests and
explicit priority/recovery reservations remain protected. Unsupported recipient
adapters retain their existing preparation/adapter blockers.

Each commit rechecks identities, ownership, lifecycle and allocation demand,
then writes one identity-bound local `auto-resource-assignments.json` entry.
The board and runtime adapters honor the same routing; newer explicit handoffs
win and replaced TPU identities invalidate old entries. Failed candidates do
not consume donor quotas, and satisfied demand produces no repeated writes.
Fleet diagnostics report REALLOCATED or BLOCKED_REALLOCATION with the reason.
Observe-only and dry-run modes do not change routing.

Storage pattern: only successful transfers replace the small controller-local
manifest, with file and directory fsync. No GCS Class A operations, artifact
copies, checkpoint layout changes, or reduction in recovery durability.

## Experiment completion releases capacity

Control-board **Mark complete** records a durable lifecycle transition. The
allocation pass releases all verified-idle running holders of COMPLETED
experiments, including their last slot and any former priority/recovery
reservation. It first covers compatible experiments with no usable resource,
then balances additional released slots across supported shared-inference
experiments. Ordinary active donors still keep one usable placement; training
and single-run inference never receive duplicate logical jobs.

Protected workload claims are retained regardless of completion. Each transfer
still requires fresh identity, READY, running holder and all-worker idle proof,
followed by a lifecycle/ownership/demand recheck. Failed verification and lack
of compatible work leave capacity pending for later cycles. Routing receipts
remain local and identity-bound, with no extra GCS operations.

## 2026-10-05: single dispatch unit
`jobman-fleet-autostart.service` (Type=simple, Restart=always, 30 s) ran the same `fleet_dispatch.py --launch`
one-shot cycle as `jobman-fleet-dispatch.timer`, sharing `external-inference-controller.lock`, so cycles ran
back-to-back (~40 CPU-s each) and saturated the controller VM. It was disabled between cycles; the timer is the
only dispatcher. Re-enable with `systemctl --user enable --now jobman-fleet-autostart.service` only if the timer is removed.
Also 2026-10-05: every cycle from 04:28 to 19:37 UTC crashed in `cycle()` (`'str' object has no attribute 'get'`)
because `deepscaler_recovery.tick()` returns one status-receipt dict, not a list of rows. `execute_adapters` now wraps a
dict result in a list. Adapter launches still ran during that window; only the dispatch report/classification was lost.
(3 tests in test_fleet_dispatch.py already failed before this change.)
Also 2026-10-05: the per-cycle TPU inventory uses `zone_listing_cloud()` (one `tpu-vm list` per zone, same identity
checks, NOT_FOUND when absent from a successful listing, exact describe fallback if a listing fails) instead of one
describe per assigned resource. Cycle 36 s -> ~15 s; previous version kept as fleet_dispatch.before-zone-listing.py.
Live check: 24 resources (20 absent, 4 READY) matched describe exactly on state, createTime and worker count.
