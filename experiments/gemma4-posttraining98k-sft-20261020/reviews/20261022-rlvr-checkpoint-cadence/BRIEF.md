# Quick read-only review: per-run checkpoint cadence + planned relaunch (pt98k RLVR, 2026-10-22)

READ-ONLY: no file changes, services, cloud/TPU access or credential files; do not import the live run controller.py
(it opens the live Jobman DB); the dev copy below is safe to test with its fixtures.

User decision (relayed by the coordinating session): "Per-run to meet 15 min (Recommended)": A every step (~12 min/step
on v5p-32), B every 2 steps (~7 min/step on v5p-64), C every step (~48 min/step, base model's long rollouts). Retention
(latest 3 + every 50th + final + restore-verified + pinned; deletes only after a newer commit; logged; scope
gs://rebecca_east5/gemma4-posttraining98k-rlvr/) has been live since 2026-10-21 (A deleted 5-40, B 10-20; logs
checkpoint-deletions.jsonl). Running attempts keep their staged checkpoint_period, so A and B need a planned relaunch
right after a committed checkpoint ("so no completed step is lost"); C (pending) gets the new cadence at its next launch.

Changes (diffs here vs live; dev copy /tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/dev/A):
1. make_plans.py: CHECKPOINT_PERIOD {'A':1,'B':2,'C':1} in the command (checkpoint_period=N) and plan['checkpoint_period'];
   durability.save_interval records steps, destination, tier, target, approval.
2. controller.py:
   - checkpoint_committed: off-period steps are read only when already known (legacy cadence checkpoints, e.g. B's 25/35
     under period 2); restore_baseline checks known committed checkpoints first (newest <= high-water mark).
   - compile_cache_key: checkpoint_period normalized to 5 (host-side orbax cadence; no compiled program depends on it),
     so the per-layout warm caches published today stay valid.
   - planned_relaunch(a, step) via relaunch-request.json {after_step, reason, approval}: acts only when the newest
     committed checkpoint >= after_step AND == the worker's current optimizer step AND checkpoint_committed(newest)
     (bucket metadata: commit timestamp + model_params + optimizer_state); stops all units (confirmed), closes the claim
     ABSENT (PLANNED_RELAUNCH), retires PENDING_RECOVERY (not a failure), renames the request, sets prefer_rid for 15 min.
   - tick: prefer_rid puts the run's own slice first in its own choice (pool_choice order), for the warm cache.
3. test_preflight.py: checkpoint_period per run (IDS), save_interval record.

Questions: 1) Can the planned relaunch lose a completed step or stop a run mid-save (save is synchronous inside train()
at the update microbatch; the next step's rollout follows)? 2) Any path where legacy checkpoints are missed (restore,
retention, verify_restore, note_checkpoints scanning only multiples of PERIOD)? 3) Is normalizing checkpoint_period in the
cache key safe? 4) Affinity vs pool priority/race-freedom. 5) Anything blocking.
Answer "Blocking issues: yes/no" then short numbered findings with file:line, severity, failure scenario.
