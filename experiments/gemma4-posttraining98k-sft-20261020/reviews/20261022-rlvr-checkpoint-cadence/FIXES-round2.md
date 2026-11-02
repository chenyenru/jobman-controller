# Round 2: fixes for the round-1 findings (Codex blocking; Fable no blockers) + ADDENDUM.md (verified cap, SFT in pool)

- Codex #1 / Fable #2 (stop race; tunix saves asynchronously, progress trails the update): planned_relaunch now requires
  the newest committed checkpoint >= after_step, EVERY worker's progress == that step (min == max), AND the checkpoint's
  bucket commit_timestamp_nsecs less than RELAUNCH_COMMIT_WINDOW = 180 s old. The next update comes >= 6-8 min after a
  commit (rollout 6-13 min + 32 microbatches), so a fresh commit is evidence step newest+1 has not completed; otherwise
  wait for the next commit.
- Codex #2 / Fable #1 (staged-period checkpoints invisible): active_periods(a) = plan PERIOD + the checkpoint_period each
  live/recent attempt was staged with; note_checkpoints scans multiples of each; checkpoint_committed(periods=...).
- Codex #3 (restore baseline): newest-first over known committed checkpoints UNION multiples of every active period.
- Codex #4 (unconfirmed planned stop -> failure path): attempt.planned_relaunch is persisted before stopping;
  observe_attempt resumes finish_planned_relaunch before the unconfirmed-stop/failure branch.
- Codex #5 / Fable #3 (durability record): save_interval_optimizer_steps / bucket_upload_interval_optimizer_steps are per
  run; cadence_tradeoff rewritten; command(run, root, name).
- Fable #6 (deploy order): make_plans first, wait for the GUARD restart (code_sha), then drop relaunch-request.json.
Files: controller-v3.diff, make_plans-v3.diff, test_controller_recovery-v3.diff, pool.json.diff, ADDENDUM.md.
Tests: dev A 87 passed. Answer "Blocking issues: yes/no" + short findings.
