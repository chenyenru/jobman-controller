# Read-only confirmation, 2026-10-21: fixes for Codex's re-review of the RLVR run A/B code

The re-review is the final answer at the end of `../20261021-rlvr-fixes-rereview/review-codex.log`: blocking findings 1–3,
should-fix 4–6 and nit 7. This round's changes are in this directory: `controller.diff`, `entry.diff` and
`runtime.diff`, all for run A at `/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020`, whose shared files
are byte-identical in run B. The tests are `test_runtime.py`, `test_controller_recovery.py` and `test_preflight.py`
(45 per run directory, all passing).

**Do not modify, run or launch anything.** No TPU, GCS, Jobman, systemd, W&B or network access, and no credential files.

For each of findings 1–7, say whether the change fixes it. Then report any new blocking issue the changes introduce.
Put the verdict first: are there blocking issues left, yes or no? Keep the review focused; this is a confirmation, not a
full re-review.

Summary of the changes:
1. **Terminal restore guard.** `sync_restored_policy` takes `total_steps`. When `optimizer_step >= total_steps` (the
   forced final save without metadata), a `restored_global_step` mismatch is tolerated and recorded as `terminal`.
   Otherwise it raises `RESTORE_GUARD`, after the `on_fail` sidecar is written.
2. **Terminal completion.**
   - The entry writes `production-progress.json` (phase RESTORED, the restored step) at learner init.
   - The controller completes when workers exited and either step ≥ FINAL with exit code 0, or `terminal_restore(a)`:
     the worker's `restore.json` shows a step ≥ FINAL and the final checkpoint is committed.
3. **Restore validation each tick.** `restore_actual` is validated on every observation until `a['restore_check']` is
   saved (ACCEPTED or BLOCK). On BLOCK, `set_blocked()` persists `STATE['blocked']` before any cleanup.
4. **Blocks survive infrastructure loss.**
   - `STATE['blocked']` is set at decision time, and `tick()` never places a blocked run.
   - `observe_attempt` runs `block_attempt` cleanup first.
   - `finish_exited_attempt` checks guard markers (sidecar or whole-log scan) before the maintenance branch.
5. **Log collection.** `collect_logs()` retries while any worker copy is `ARCHIVE FAILED`, for up to 3 ticks, then goes
   on. Both guards write the attempt-tagged sidecar `audit/guard-failure.json`, which the probe reads.
6. **Unseen steps.** `assert_advanced(before, after)` around each update requires every completed step in
   `(before, after]` to be verified, including steps never observed.
7. **Comments** now describe the explicit sync as protection; this configuration already syncs through
   offload/sharing.
