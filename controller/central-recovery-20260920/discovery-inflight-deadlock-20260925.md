# v6e-32 capacity recovery deadlock, 2026-09-24/25

## Symptom

All six us-east5-b v6e-32 recovery slots stopped issuing fresh requests for ~11h:
`us-east5-v6e32-five-20260914:0`–`:4` and `us-east5-b-v6e32-extra-20260915:0`.

Each sat at `action: blocked`, `phase: requesting`, retrying every 2s with
`error: "Failed candidate is registered elsewhere; cleanup paused"`
(`queue-recovery-20260914/replacement_recovery.py:125`). Their replacement candidates were
all `FAILED` in the cloud. Starved `gemma_grpo_v6e32` (PENDING_CAPACITY, step 0),
`gemma4-base-grpo-v6e32-staged-east5-20260917`, and DeepScaleR.

## Cause

`rebecca_capacity.py` was edited at 2026-09-24 16:04:49 ("deepscaler-visibility") to stop
deferring registration on the `jobman-recovery` label alone — correct on its own terms, since
that label is a creation-time tag that is never cleared, and deferring on it hid nodes
stopturn's controller had abandoned to preemption from every other workload.

The replacement guard it consulted, `staging_reservations.reservations()`, only covers nodes
where a *workload* controller is actively staging (it reads `controller-state.json` phases and
checks the recovery unit is live). It cannot see the queue-recovery loop's own in-flight
replacement candidates, which no workload is staging on yet.

So from 16:06 onward, `register_nodes` registered in-flight candidates as fresh
`rebecca-discovered-*` resources whenever one was briefly READY/HEALTHY. When each was then
preempted to `FAILED`, `replacement_recovery.py`'s cleanup guard — which refuses to delete a
name registered under another resource — found the loop's own candidate and stopped. No
cleanup means no new replacement, so the slot froze. Six rows were created between 16:06 and
16:17; the first block was logged at 16:39.

`matches()` filters to v6e-32 only and `BUCKETS` includes `us-central1-b`, so the seven
central1-b v6e-32 slots were exposed to the same trap and escaped only by not being
READY/HEALTHY at a discovery poll.

## Fix (2026-09-25)

- `rebecca_capacity.py`: added `inflight_replacements()`, which reads
  `queue-recovery-20260914/recover-all-ongoing-journal.json` and returns each live entry's
  current `replacement.new` (the candidate) and `replacement.old` (the original being
  released). A completed handoff moves the pair into `replacement_history` and clears
  `replacement`, so the view only covers genuinely in-flight names. `register_nodes` now
  defers on `reservations()` *or* this view. Both are needed and neither subsumes the other.
- `test_rebecca_capacity.py`: added coverage for a labeled in-flight candidate being deferred,
  and for the journal view excluding completed handoffs. Existing tests now inject `inflight`
  explicitly so they do not read the live journal.
- Restarted `jobman-central-recovery.service` (new pid, `controller.code_sha` confirmed against
  disk) *before* clearing rows, so discovery could not re-register during the window.
- Cleared the six stale rows with the existing `reconcile_discovery.py --apply`, which maps each
  `rebecca-discovered-*` alias back to its canonical owner, preserves any row with workload
  history, and drops it from the board registry. All six released; none had history.

## Outcome

Five slots (`us-east5-v6e32-five-20260914:0`–`:4`) cleaned up and issued fresh requests within
~6 minutes; all five reached `PROVISIONING`.

`us-east5-b-v6e32-extra-20260915:0` also cleaned up (its stale candidate
`...r5f7a0be693a1c6d07537` is gone from the zone) and is retrying correctly, but cannot submit:
us-east5-b is at exactly 40/40 `QueuedResourcePerProjectPerZone`, and 33 of those 40 belong to
other users. None of rebecca's 7 are in a terminal state, so there is nothing of ours to
reclaim. `resource_quota()` classifies this limit correctly as a resource quota, so it retries
per slot every 90s without pausing the fleet, and will submit as soon as a zone slot frees.
This is an external constraint, not a recovery defect.

## If this recurs

`reconcile_discovery.py` (dry run by default) is the right tool — it is journal-backed and
refuses to touch rows with workload history. A slot stuck at `blocked` with "registered
elsewhere" for more than a few minutes is this bug, not capacity scarcity: capacity scarcity
shows as `replacement-waiting` / `WAITING_FOR_RESOURCES` instead.
