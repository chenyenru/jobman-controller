# Read-only confirmation 2, 2026-10-21: the issues from `../20261021-rlvr-fixes-confirm/review-codex.log`

That confirmation, Codex's final answer at the end of the log, found:
- a new blocking issue: premature terminal completion;
- two partial fixes: #4 (a guard sidecar was persisted late) and #5 (`block_attempt` retired without logs, and retries
  overwrote good copies).

This round's change is `controller.diff` in this directory, for run A's `controller.py` at
`/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020`; run B's copy is byte-identical. The tests are in
`test_controller_recovery.py` (48 per run directory, all passing). Do not modify, run or launch anything: no TPU, GCS,
Jobman, systemd, W&B or network access, and no credential files.

Changes:
- **Completion** requires all of these:
  - every worker has exited with exit code 0;
  - there is no recorded guard failure;
  - either step ≥ FINAL, or every worker's attempt-tagged `restore.json` shows a step ≥ FINAL and the final checkpoint is
    committed.
- **FINISHING:** if only some workers have exited, all with code 0, the controller waits for the rest (up to 30 min).
  Otherwise the ordinary failure path runs.
- **Guard sidecar:** a detected `guard-failure.json` immediately calls `set_blocked()`, which persists the block, then
  `block_attempt()`.
- **`block_attempt()`** waits for `collect_logs()` (up to 3 tries) before retiring.
- **`archive_worker_logs()`** never overwrites an already collected non-failed copy.

Answer briefly. Verdict first: are there blocking issues left, yes or no? Then say whether each of the three items is
fixed, and list any new blocking issue.
