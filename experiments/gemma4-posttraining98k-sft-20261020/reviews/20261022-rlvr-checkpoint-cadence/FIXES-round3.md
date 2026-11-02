# Round 3: the two round-2 blockers (Codex) + Fable round-2 #1
- Codex r2 #1 (commit-age window is not a boundary): replaced by at_boundary(): EVERY worker's progress record (written by
  the entry after every update_actor call, i.e. per microbatch) shows optimizer_step == N AND microbatch == N*accum, where
  accum = 32 // layout micro (>= 8 here; auto-stop refused when accum < 2). Step N+1's update happens inside its LAST
  microbatch call, so while every worker sits at microbatch N*accum, N+1's update is >= accum-1 full microbatch calls away,
  independent of when N's async save commits. N must also be committed (bucket metadata) and >= after_step.
- Codex r2 #2 (stop retries bypass the guard): a retry first re-observes; if every worker is still active and any has
  left the boundary, the planned stop is withdrawn (planned_relaunch and stop_results cleared, request kept) and re-armed
  for the next commit. If some workers are already stopped, training cannot progress (collectives), so stopping continues.
- Fable r2 #1: the claim is closed via observe_absence (tolerates LOST rows) instead of STORE.observe.
Files: controller-v4.diff (vs live). Tests (dev A): 88 passed, incl. test_planned_relaunch_needs_the_exact_boundary_on_every_worker,
test_undelivered_planned_stop_is_withdrawn_once_training_moves_on, test_unconfirmed_planned_stop_resumes_as_planned_not_as_a_failure.
Entry progress write: /home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020/gemma_production_entry_20260919.py
(measured wrapper around RLEngine.update_actor). Answer "Blocking issues: yes/no" + short findings.
