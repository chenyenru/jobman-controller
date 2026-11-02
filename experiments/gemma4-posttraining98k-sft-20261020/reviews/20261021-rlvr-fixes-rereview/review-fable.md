# Fable re-review (read-only, model fable), 2026-10-21: RLVR run A/B review fixes

Transcribed from the subagent's final report (55 tool uses, ~21 min).

## Verdict: blocking issues: NO
- **Operational preconditions for the resume (not code defects):**
  - Run A's lifecycle must be set back to ACTIVE.
  - The run-A unit must be restarted on the new code: confirm a new `code_sha` and rerun the three test files first.
- **Item 1, restored policy in vLLM (traced at tunix c4ec573d):**
  - `MaxTextVllmRollout.__init__` → `load_checkpoint` loads the SFT actor into vLLM, before the trainer exists.
  - `PeftTrainer.__init__` → `maybe_restore` restores the model and optimizer in place.
  - Then `del rollout_actor` → `_maybe_offload_model_to_cpu(actor, ACTOR)`. `offload_to_cpu` is True:
    `runtime_patch.py:360-364` maps it to `rl_offload_to_cpu`. This calls `_update_models_sharing_weights`, then
    `rollout.update_params`, because ROLLOUT is in the actor's sharing map: `r2m[ACTOR]==r2m[ROLLOUT]` at init in the
    non-Pathways path.
  - So the restored weights already reach vLLM before `RLLearner.__init__`. The r1 log shows that second init-time sync.
  - The explicit sync is redundant for this layout but safe: the same call as `sync_weights`, ~8 s, no new peak, outside
    the serial-residency cycle, and `global_steps` untouched. Keep it as protection if a layout ever ran without offload.
## Should-fix (applied 2026-10-21)
- **S1:** blocker detection relied on the 6-line diagnosis window.
  - Now: the whole archived log is scanned, and every worker writes `audit/data-order-failure.json` before raising.
- **S2:** the restore identity was recorded but never compared.
  - Now: a worker restore below the controller's latest committed checkpoint stops the attempt (confirmed) and BLOCKs
    with the lost-step count (`RESTORE_GUARD`).
- **S3:** `sync_restored_policy` now raises `RESTORE_GUARD` if `restored_global_step != optimizer_step`.
## Nits
- N1 applied: a describe without an `id` is not a replacement.
- N2 applied: a fingerprint error is recorded, never fatal.
- N3 applied: `status()` clears more stale keys.
- N4 applied: worker 0 appends `GRPO_REWARD_STATS` to `audit/reward-stats.jsonl`.
- N5 applied: the BLOCKED instruction says to stop the unit before editing state.
- N6 not applied: a post-sync vLLM-side fingerprint.
## Verified correct (summary)
- **Items 2–8:** replacement detection, confirmed stops (including collected systemd-run units), lifecycle gating in
  `tick()` and inside the board lock before claim, the guard's exact multiset with 2 reward calls × 128 per step, and
  restore identity from `restore.json`.
- **Reward:** values unchanged against the staged copy, with loud grader integrity.
- **Small items:** the KV diagnosis, the cadence note, and the lock and owner checks in `queue_gate` and `take_v5p64.py`.
- **Consistency:** the bundle, `required` and `watch` lists, `entry_sha256`, and A/B byte-identity.
- **Scope:** no HF publication, no cross-region copy, no capacity deletion.
