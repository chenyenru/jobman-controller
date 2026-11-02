# Durable TPU capacity replacement

Implemented 2026-09-15 in replacement_recovery.py, invoked by recover_all_ongoing.py.

For an enrolled FAILED or SUSPENDED Spot request, recovery persists a deterministic replacement identity before submitting an identical accelerator/runtime in the same zone. It polls asynchronous operations, keeps pending capacity requests, retries quota failures with the same identity, and rotates failed replacement candidates only after their terminal resources are removed. Intent and operation records survive service restarts.

The original is preserved until the replacement queue is ACTIVE and VM is READY. Handoff requires the original VM to be conclusively terminal or absent, a valid preservation monitor, and no active native or external workload ownership. The database transaction checks identity, generation, ownership, and uniqueness before changing the existing logical slot to its replacement. A crash between database handoff and manifest persistence is repaired from the journal. Cleanup subsequently removes only terminal original resources, rechecking replacement readiness each pass. A second preemption preserves prior originals and starts another replacement generation.

This is capacity recovery. It does not launch or resume training or evaluation; workload adapters retain their ownership, checkpoint, configuration, and launch validation responsibilities. Unresolved owners block handoff.

## Rollout

Service: jobman-all-ongoing-recovery.service (user systemd, restart enabled).
Enrollment: all-ongoing-recovery-targets.json, per-target replacement_recovery: true.
Journal: recover-all-ongoing-journal.json. Status: recover-all-ongoing-status.json.

Replacement rollout is enabled for the live pilot europe-west4-v6e8-extra-20260914:0. Other enrolled slots retain their existing behavior; terminal replacement is gated until enabled. In-progress replacements resume from their journal even if the flag is subsequently removed; removing the flag is not cancellation.

Live pilot verification on 2026-09-15: the daemon attempted replacement creation, but GCP returned RESOURCE_EXHAUSTED for the 64-chip Europe v6e Spot quota. The project also returned its 500-per-minute TPU API mutation rate limit. The durable state remains requesting with intent=create, and the daemon retries automatically. No replacement creation, live handoff, or original cleanup has yet been verified. The original remains preserved. Resolving quota/capacity is necessary to complete the live lifecycle.

## Validation

12 focused replacement tests cover creation, operation polling, quota retry identity, readiness, provenance, ownership-sensitive handoff, crash recovery, cleanup, failed candidate rotation, and repeated preemption. The full lifecycle test uses the real temporary Jobman database with mocked cloud responses.

4 database tests cover generation fencing, duplicate identity rejection, and native/external owner rejection. 19 existing recovery tests also pass. These tests do not substitute for successful live cloud handoff.

## Correction: replacement must precede deletion

The user clarified that a replacement request must be ongoing before deletion starts. Terminal-first quota release has been removed from code and enrollment. The controller again preserves originals until the replacement is ACTIVE, its VM READY, and identity handoff verified; a waiting request alone does not guarantee capacity. Quota rejection never authorizes deleting the original.

Incident on 2026-09-15: between 10:20:50 and 10:21:58 UTC, the earlier terminal-first rollout deleted the three suspended Europe originals (one v6e-16 and two v6e-8). Their journal entries retain original_released=true and durable replacement recipes. Replacement submission remains quota-blocked and will retry. Those deletions cannot be undone. The earlier 16-test quota-release suite was superseded when that path was removed; the original 12 replacement tests remain applicable.

## Current policy: concurrent requests and deletion

The user clarified the intended sequence: start requesting the replacement, retry every two seconds, and concurrently delete the verified terminal original in another process. This supersedes the prior ACTIVE-before-delete policy for the three Europe slots with `concurrent_recovery: true`.

Each selected slot now has an independent supervised requester. After its first actual POST attempt returns or raises (quota rejection included), it durably records that attempt and starts a separate cleanup process. Cleanup requires exact identity, generation, terminal cloud state, and no workload owner; its operation journal is separate from the requester journal. The requester continues with the same deterministic name/idempotency key while cleanup proceeds. An accepted request is polled rather than duplicated. Logical handoff still waits for ACTIVE/READY plus completed cleanup and ownership fencing.

Retries target a two-second start-to-start interval without overlapping API calls. Cloud response latency, authentication, and throttling can extend this interval; no client loop can guarantee capacity allocation. Other fleet slots retain their existing five-second round loop. File locking and merge-by-owned-slot prevent separate processes from overwriting each other's durable journal entries. The systemd parent supervises requester processes, and each requester supervises its cleanup child.

Validation: six concurrent-recovery tests plus twelve replacement state-machine tests. The three prior originals were already deleted, so the next preemption is needed to observe actual concurrent deletion live; their outstanding replacement submissions now use the two-second workers.

## Fleet-wide rollout

Concurrent recovery is enabled for all 29 enrolled requested slots, across all six enrolled zones and accelerator types. The cloud inventory audit found 27 existing Rebecca requests and no unenrolled Rebecca request in those zones; missing enrolled slots remain requested. Historical deleted Jobman rows are not revived as additional capacity.

Every slot has a supervised requester process. Missing/failed capacity uses a two-second target retry cadence, with separate terminal cleanup after the first submission attempt. Accepted, waiting, and active cloud requests are monitored every 30 seconds without duplicate POSTs. All worker API calls share a local 360-calls/minute budget to leave headroom under the observed project limit of 500; API latency, that shared budget, and external throttling can extend retry intervals. Workload ownership and terminal-state checks still gate destructive recovery.

Eight concurrent-controller tests cover ordering, cleanup ownership, process deduplication, journal merge isolation, handoff, cadence and shared API pacing. The systemd controller supervises worker processes and restarts on failure.

## Incident 2026-10-03: controller reboot stalled all recovery

The controller VM rebooted at ~05:07 UTC. Two reboot hazards stopped every slot for ~3.5 h with the unit still `active`:

1. `pace_api()` persisted a `time.monotonic()` reservation in `recovery-api-pacing.lock`. Monotonic time resets on boot, so every worker computed a ~20-day sleep. Fixed: the reservation is now wall-clock and any value >600 s in the future is discarded (`test_stale_reservation_after_reboot_does_not_stall`). Backup: `concurrent_recovery.py.bak-20261003-monotonic`.
2. Jobman queue supervisors (tmux, `--adopt-existing`) do not survive reboot; `guard()` then fails on the dead `supervisor_pid`. At 08:47 UTC the seven us-east5 enrolled queues were restarted with `jobman queue start <snapshot> --adopt-existing`. Queues in other regions were not restarted in this pass.

## 2026-10-03: dead queue supervisors no longer block FAILED recovery

After the 05:07 UTC controller reboot, `guard()` crashed reading
`/proc/<dead supervisor_pid>/cmdline`, so FAILED/SUSPENDED replacements were never
cleaned up or retried (17 slots blocked). `AllOngoingRecovery.guard` now restarts a
dead supervisor with `jobman queue start --adopt-existing` (via `systemd-run --user
--scope`, per-queue lock, 120 s cooldown), and only for queues whose DB status is
RUNNING/STARTING. STOPPING/STOPPED queues stay blocked with an explicit message. The
slot waits until the supervisor is RUNNING, then normal recovery continues. The status
file now reports `controller.code_sha`. Backups: `*.bak-20261003-supervisor`.

## 2026-10-04: asia-northeast1-b v6e-32 ×10 enrolled

The user reported that the asia-northeast requests were suspended and that Jobman did not recover them.
- Cause: queue `asia-northeast1-b-v6e32-ten-20261002` (created 2026-10-02) was never added to `all-ongoing-recovery-targets.json`. Its supervisor does not detect suspension, and the Jobman database still showed all 10 slots as PROVISIONING.
- At 02:07 UTC the 10 slots were enrolled with `replacement_recovery` and `concurrent_recovery`, using the same settings as the other targets (`enroll_asia_ne1b_v6e32_ten_20261004.py`). The backup of the previous list is `all-ongoing-recovery-targets.json.before-asia-ne1b-ten-20261004`.
- By 02:11 UTC all 10 replacements had been created and were WAITING_FOR_RESOURCES.

## 2026-10-09: board assignment lock starvation fixed

Symptom (~07:45–08:40 UTC): `~/.local/state/jobman/board-assignment-requests.lock` (`jobman.board_assignments.request_lock`) had 1 holder + 20 waiters; `fleet_dispatch.py --launch` and other board editors queued behind it.
- Cause 1: `cleanup_step()` and the replacement handoff held `request_lock` across `c.api()` calls, each of which sleeps in `pace_api()` (shared 120 calls/min; backlog was ~9 s/call). Measured over 120 s: lock held 110.5 s (92%), median hold 9.6 s, max 24 s. flock is unfair, so some waiters starved for 2+ days.
- Cause 2: `ensure_cleanup()` keyed workers by candidate label. Each failed-candidate retry changes the label, so slot `olmo3-v6e8-retry4-east5b-20260826:2` (gen 40, 19 attempts) accumulated 20 cleanup workers. All of them polled the same original `…-rdebc078e137b06138b10`, whose VM has been `DELETING` since 2026-10-06 ~20:58 UTC (QR SUSPENDED), every ~2 s under the lock.
Fix (code_sha f39e42acbbee2c1c → ef38ba562906ad5e; backups `*.bak-20261009-boardlock`):
- Guard (incl. any supervisor restart), generation check and all cloud GETs now run before the lock. Under the lock only: an evidence-age check (≤60 s, otherwise re-read), `guard(r, restart=False)`, the generation check, the journal intent and, for cleanup, one DELETE pre-paced and pre-authenticated via `reserve_api()` and sent with `api_reserved()` (single attempt, no gcloud refresh, no sleep). The handoff makes no cloud call under the lock (DB CAS + manifest only).
- There is now one cleanup worker per (original, generation), with lock `cleanup-original-<key>.lock`. Completion recorded under any label of that original releases it. A cleanup that is blocked waits 30 s between checks instead of 2 s.
- Restarting the unit retired the 20 redundant workers. After the fix, over 120 s: lock held 1.0 s total, max 0.72 s, 0 waiters. Tests: 53 passed, including 7 new tests in `test_concurrent_recovery.py`.
Still open: the original `…rdebc078…` VM is still stuck in DELETING, so cleanup for that slot keeps retrying every 30 s. Because the evidence check skips stale evidence, a lock wait of more than 60 s now delays a mutation instead of acting on old reads.

## 2026-10-09: originals stuck in DELETING after a failed DeleteNode

The `DeleteNode` for `…-rdebc078e137b06138b10` (op `operation-1791320720212-65d325b350139-e9e9a881-f3cc6c6d`) failed server-side on 2026-10-06 21:09 UTC with code 13 ("please try again"). The node stayed DELETING, the cleanup dropped the failed operation, and every later pass rejected DELETING as "not conclusively terminal", so the delete was never re-sent. The user deleted the node manually around 08:57 UTC on 2026-10-09. Cleanup then deleted the SUSPENDED QR and finished at 08:58 UTC, and the slot shows `original_preserved: false`.
Fix (code_sha → ef018ee764095489; backups `*.bak-20261009-deleting`): `replacement_recovery.deletable()` now treats a DELETING node as deletable, but only when its queued resource exists and is FAILED/SUSPENDED. It is used by concurrent cleanup, failed-candidate cleanup and post-handoff original cleanup, so a failed delete is retried. The generation check, the guard and the board-lock re-fence still apply. Four new tests were added (57 pass).

## 2026-10-09 14:34 UTC: finished cleanup workers reaped

Re-audit after a report that `request_lock` was queued behind ~20 instances of `recover_all_ongoing.py`. That report described the pre-08:49 tree: PID 4695 was the retry worker for `olmo3-v6e8-retry4-east5b-20260826:2`, and PID 1680033 was one of its label-keyed cleanup workers. Its hold on `retry-five.lock` was the parent's single-instance fds, inherited across fork. The fixes above already removed that cause. At 14:30 UTC there was 1 supervisor plus 40 retry workers (40 targets), no live cleanup workers, and no holder or waiter on the board lock.
- Remaining gap: when a cleanup finished, `ensure_cleanup()` returned early without joining the worker, which left one `<defunct>` process per replacement generation (6 were present). It now joins and drops every exited worker before checking completion.
- Fix: code_sha ef018ee764095489 → dc5fa6441b0c911d; backups `*.bak-20261009-reap`; one new test (38 pass in the concurrent/replacement/preemption suites). The unit was restarted at 14:34:09 UTC, when no worker was mid-mutation. The status file reports the new sha, all 40 workers refreshed, and the board lock is uncontended.

## 2026-10-12: us-east5-b v6e-64 ×1 enrolled

User request: start a new v6e-64 request.
- New queue `us-east5-b-v6e64-one-20261012` (`us-east5-b-v6e64-one-20261012.yaml`: spot, bucket `rebecca_east5`, capacity 1). The supervisor runs under a `systemd-run --user --scope` with `--adopt-existing`.
- Slot `us-east5-b-v6e64-one-20261012:0` was enrolled with `replacement_recovery` and `concurrent_recovery` (`enroll_east5b_v6e64_one_20261012.py`). The backup is `all-ongoing-recovery-targets.json.before-east5b-v6e64-one-20261012`. 41 targets in total; `jobman-all-ongoing-recovery.service` was restarted, with code_sha unchanged.
- At 05:41 UTC the queued resource `rebecca-jobman-east5b-v6e64-one-20261012-1` was WAITING_FOR_RESOURCES. No experiment is assigned to it yet.
- The deletion of `tpuswarm-v6e8-east5b-3439-7bfcb694-head-bc9vfp3m-tpu-q` was not done. It is a FAILED queued resource owned by another user (skypilot-user sk7524), so it needs the user's confirmation.

## 2026-10-16: us-east5-b v6e-32 ×2 enrolled

User request: "request two more v6e-32 that starts the request once i delete" (suspended v6e TPUs), then "successfully deleted. request now".
- New queue `us-east5-b-v6e32-two-20261016` (`us-east5-b-v6e32-two-20261016.yaml`: spot, bucket `rebecca_east5`, capacity 2,
  TPU names `rebecca-jobman-east5b-v6e32-two-20261016-{1,2}`). The first start was plain, because a new queue can't adopt. It was then replaced
  by a `--adopt-existing` supervisor, which recovery requires ("Preservation monitor unavailable" otherwise); no TPU existed at either step.
- Gate: `watch_then_enroll_east5b_v6e32_two_20261016.py` (unit `watch-east5b-v6e32-two-20261016.service`, now finished and disabled).
  It was triggered manually after the user's message. It enrolled both slots (`enroll_east5b_v6e32_two_20261016.py`; backup
  `all-ongoing-recovery-targets.json.before-east5b-v6e32-two-20261016`). Targets 41 → 43; recovery restarted, code_sha dc5fa6441b0c911d unchanged.
- 20:08 UTC: both slots blocked by 429 `QueuedResourcePerProjectPerZone` (limit 40 in us-east5-b, 40 used). The 40 are:
  tpuswarm 18, taiming 11 (6 SUSPENDED + 5 FAILED v6e-16), rebecca 9, yufeng 2. Recovery retries every 90 s.
  tpuswarm creates new requests continuously and can take freed slots first. No experiment is assigned to these slots yet.

## 2026-10-20: us-east5-b v6e-32 ×3 enrolled for the PostTraining9.8k SFT checkpoint eval

User request: "request three at my request and assign them for posttraining9.8k sft checkpoint evaluation", then "i deleted them, request
the three v6e-32s now". The user deleted three v6e-32s (`yufeng-v6e-32-*`) themselves to free us-east5-b queued-resource quota.
- New queue `us-east5-b-v6e32-three-20261020` (`us-east5-b-v6e32-three-20261020.yaml`: spot, bucket `rebecca_east5`, capacity 3,
  TPU names `rebecca-jobman-east5b-v6e32-three-20261020-{1,2,3}`). It was started plain once to register it, then replaced by a
  `--adopt-existing` supervisor (`systemd-run --user --scope`).
- All three slots were enrolled with `replacement_recovery` and `concurrent_recovery` (`enroll_east5b_v6e32_three_20261020.py`;
  backup `all-ongoing-recovery-targets.json.before-east5b-v6e32-three-20261020`). Targets went 43 → 46; recovery restarted, code_sha
  dc5fa6441b0c911d unchanged.
- 22:01:48 UTC: all three queued resources were created and are WAITING_FOR_RESOURCES.
- Assigned to `gemma4-26b-a4b-posttraining98k-sft-eval-20261020` on the board (v6e-32 added to its compatible accelerators) and in
  the central `capacity_reservations` (unit `gemma4-pt98k-eval-supervisor.service`), by
  `/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/assign_v6e32_three_20261020.py`. The eval uses them only once its
  manifest has a v6e-32 layout.

## 2026-10-21: europe-west4-a v6e-8 ×7 enrolled for base-model sampling

User request: "delete the suspended v6e-8 in europe-west4-a and replace them with my requests. use them to run base model
sampling". The user chose to delete all 7 of linrong's suspended v6e-8 requests, create 7 new spot v6e-8 requests, and
use all of them concurrently.
- Deleting linrong's 7 SUSPENDED queued resources (`linrong-v6e-8_000089/100/178/180/182/183/193`, created 10-19) was
  **denied by the permission classifier** (interfering with another user's workloads). It was left to the user and not
  worked around.
- New queue `europe-west4-a-v6e8-seven-20261021` (spot, bucket `rebecca_europe_west4`, capacity 7, TPU names
  `rebecca-jobman-euw4a-v6e8-seven-20261021-{1..7}`). It was started plain, then switched to an `--adopt-existing`
  supervisor.
- All 7 slots were enrolled with `replacement_recovery` and `concurrent_recovery` (`enroll_euw4a_v6e8_seven_20261021.py`,
  backup `all-ongoing-recovery-targets.json.before-euw4a-v6e8-seven-20261021`). Targets went 46 → 53, and recovery
  restarted.
- 19:37 UTC: all 7 are blocked by 429 `TPUV6EPreemptiblePerProjectPerRegion/PerZoneForTPUAPI` (europe-west4 spot v6e
  quota), the same as the 3 older europe-west4 slots. Recovery retries every 90 s.
- The slots are assigned to `gemma4-base-sampling-gsm8k-euw4-20261016` on the board and in the central reservations, via
  `controller/capacity-handoff/capacity_handoff.py`.

## 2026-10-21: us-east5-b v6e-32 ×2 enrolled (no experiment yet)

User request: "on us-east5-b, request two additional v6e-32".
- New queue `us-east5-b-v6e32-two-20261021` (spot, `rebecca_east5`, capacity 2, TPU names
  `rebecca-jobman-east5b-v6e32-two-20261021-{1,2}`). It was started plain, then switched to an `--adopt-existing`
  supervisor.
- Both slots were enrolled with `replacement_recovery` and `concurrent_recovery` (`enroll_east5b_v6e32_two_20261021.py`,
  backup `all-ongoing-recovery-targets.json.before-east5b-v6e32-two-20261021`). Targets went 53 → 55, and recovery restarted.
- 19:43 UTC: both are blocked by 429 `QueuedResourcePerProjectPerZone` (limit 40 in us-east5-b). The zone holds 41
  queued resources: rebecca 14 (3 ACTIVE, 11 PROVISIONING) and tpuswarm 27 (2 ACTIVE, 21 PROVISIONING, 3
  WAITING_FOR_RESOURCES, 1 FAILED). Recovery retries every 90 s.
- 20:24 UTC (user: "assign the two v6e-32 to the eval"): assigned to `gemma4-26b-a4b-posttraining98k-sft-eval-20261020`, on the board and in the central reservations, via `controller/capacity-handoff/capacity_handoff.py`.
