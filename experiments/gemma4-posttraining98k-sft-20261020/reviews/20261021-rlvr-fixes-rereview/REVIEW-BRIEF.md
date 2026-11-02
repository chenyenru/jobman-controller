# Read-only re-review, 2026-10-21: RLVR run A/B fixes for the 20261021 code review

Review the fixes made in response to the earlier review. That review is in
`../20261021-code-review/` (`SUMMARY.md`, `review-fable.md`, and the final answer at the end of `review-codex.log`).

**Do not modify, run, stage or launch anything.** No TPU, Cloud Storage, Jobman, systemd or W&B actions, and no network.
Do not read credential files (~/.netrc, *.env, keys). Report findings only. Rank each finding **blocking** (wrong
results or broken recovery), **should-fix** or **nit**, with file:line, a concrete failure scenario and a suggested fix.
State what you verified as correct. Put your verdict first: are there blocking issues, yes or no?

## Code (run A; run B's files are byte-identical apart from plan/data/prepare_and_run.sh)
- Run dir: `/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020`.
- Diffs in this directory:
  - `controller.diff`: `controller.py.before-review-fixes` → `controller.py`.
  - `entry.diff`: `gemma_production_entry_20260919.py.before-review-fixes` → current.
- New files:
  - `pt98k_runtime.py` (DataOrderGuard, sync_restored_policy);
  - tests `test_runtime.py` and `test_controller_recovery.py`.
- Changed files:
  - `pt98k_reward.py` (no pre-change copy: grader loading now outside the per-answer try, plus GRPO_REWARD_STATS);
  - `test_preflight.py`;
  - `../pt98k-rlvr-20261020/make_plans.py` (cadence note);
  - `../pt98k-rlvr-20261020/take_v5p64.py` (one-off hand-off script).
- Pinned dependencies for reasoning about behaviour:
  - tunix `c4ec573d` (`/home/rebecca/repo/sft-rl-code/third_party/tunix`, read with `git show c4ec573d:<path>`);
  - MaxText source in `/tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/maxtext-src` (extracted
    `source.tar.gz`).

## What was asked and what changed
1. **Stale vLLM weights after a restore** (Codex blocking #2).
   - The entry wraps `RLLearner.__init__`: if the restored optimizer step is > 0, it calls
     `engine.rollout.update_params(nnx.state(actor, nnx.Param), (nnx.Param,))` once, without changing `global_steps`.
   - It writes `audit/restore.json` and prints `GRPO_RESTORE`.
   - Finding to check: r1's first rollouts after its restores (steps 100, 175 and 195; per-attempt audit files in GCS)
     score reward 0.87–0.93 with format ~1.0, vs 0.61 / 0.086 at base step 1. So in this configuration tunix already pushed
     the restored weights.
     - Claimed path: `RLCluster.__init__` → `_maybe_offload_model_to_cpu(actor_trainer.model, ACTOR)` after the trainer
       restore → `_update_models_sharing_weights` → `rollout.update_params` when ROLLOUT is in the actor's sharing map.
     - Is that path real for this config (offload on, and the rollout listed in the actor's backbone sharing map)?
     - Is the explicit sync redundant but safe, including memory at learner init and its interaction with
       `gemma_serial_residency`?
2. **Same-name replacement TPU** (Codex blocking #3): `observe_attempt`'s `not matching` branch.
3. **Failed peer stops** (Codex blocking #4): `stop_workers` and `finish_exited_attempt`, which keep the attempt until
   every unit is confirmed inactive/failed.
4. **Jobman pause/completion overridden** (Codex blocking #5):
   - `lifecycle()` is read in `tick()` before placement and the queue hand-off, and again in `launch()` before the claim;
   - launch no longer sets ACTIVE.
5. **DATA_ORDER_GUARD.**
   - The exact multiset: 32 rows × 8 per step (`pt98k_runtime.DataOrderGuard`), plus `assert_complete` after the optimizer
     advances.
   - A guard failure becomes `STATE['blocked']`, not a retry loop.
6. **Restore identity:** taken from the worker's `restore.json` (`a['restore_actual']`), not `restore_baseline()`.
7. **Reward grader:** initialization and integrity failures now raise; per-answer grader errors and parse failures are
   counted in `GRPO_REWARD_STATS`.
8. **Small items:**
   - S4 is documented, and the `ended_at_turn_open` fraction is logged;
   - N6: a status-file fallback when `systemctl show` fails, and `stop` catches every exception;
   - N8: GRPO_KV_CAPACITY is in `failure_diagnosis`;
   - N7: a cadence tradeoff is recorded in the plan.
   - The queue hand-off now edits the central config under the board lock, only from the expected owner.

## Constraints
- Experiment semantics must be unchanged: recipe, data order, reward values, batch and precision.
- Run A is paused at RL step 49. It will resume from committed checkpoint 45 when the replaced v5p-64 is READY.
- Project rules: `/home/rebecca/AGENTS.md`.

## Update after Fable's re-review (`review-fable.md`, no blocking issues)
Fable's S1–S3 and N1–N5 are applied in the current code and diffs:
- **Blockers:** the whole archived log is scanned for DATA_ORDER_GUARD/RESTORE_GUARD, and every worker writes
  `audit/data-order-failure.json`.
- **Restore checks:** a restore below the committed checkpoint is blocked (`block_attempt`); `sync_restored_policy`
  raises on a `restored_global_step` mismatch.
- **Small items:** a describe without an id is no replacement; the fingerprint is non-fatal; more status keys are
  cleared; worker 0 appends `audit/reward-stats.jsonl`.
- **Tests:** 38 per run directory, all pass.

Review the current code. Fable's findings are input, not ground truth.
