# Quick read-only review, 2026-10-22: run C (PostTraining9.8k RL-Zero from the base) plus the v6e-32 guard follow-ups

**Context.** Runs A and B (SFT updates 309/103 → RLVR) are training on us-east5-b v6e-32 with the guarded 8,192-token layout.
The earlier review of that layout and placement is in `../20261022-rlvr-v6e32-layout/` (Codex and Fable).
- **This round adds run C:** GRPO β=0 from the Gemma 4 base the SFT started from, 618 steps. RL step k = the SFT's
  update-k batch for k = 1..618, both epochs. Same recipe and reward as A/B; v6e-32 only.
- It also applies the earlier review's follow-ups:
  - Codex blocking: `status()` erased `disabled_layouts`.
  - Fable should-fixes: an unhealthy node at exit is not a layout failure; the restore record proves the training program
    started when logs are lost; a layout validated by a sibling run counts.

**Do not modify, run or launch anything.** No TPU, GCS, Jobman, systemd, W&B or network access, and no credential files.
Put the verdict first: are there blocking issues, yes or no? Then rank findings with file:line and a concrete failure
scenario. Keep it focused.

## Code
- Run dirs:
  - `/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020` (A);
  - `.../pt98k-sft103-rlvr-beta0-20261020` (B);
  - `.../pt98k-base-rlvr-beta0-20261022` (C, new; unit `gemma4-pt98k-base-rlvr.service`, not started yet).
  - Shared files are byte-identical across all three.
- Diffs here:
  - `controller.diff` (this round), and `controller-since-v6e32.diff` (all v6e-32 work);
  - `make_plans.diff` (run C plan, `init_checkpoint` kinds, `siblings`, per-run `resource_id`).
- Also changed:
  - `prepare_and_run.sh`: the start checkpoint's commit is read from `plan.init_checkpoint.commit_metadata`;
  - `pt98k_reward.py`: `GRPO_REWARD_STATS` adds `format_ok` and `has_think_close`;
  - `../pt98k-rlvr-20261020/build_data.py`: adds run C. A/B outputs are byte-identical; C's data is in `data/C/`.
- Tests: 62 per run directory, all passing.
- Run C's `validate_config` passes on CPU against r1's v6e-32 resolved config.

## Check in particular
1. **Run C's start**, `init_checkpoint.kind='base'`:
   - load path `gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items`, the same path
     the GSM8K RL-Zero runs loaded;
   - commit marker `.../0/_CHECKPOINT_METADATA`;
   - fresh optimizer.
   - Anything in the entry or controller that assumes an SFT start (`restore_check`, terminal restore, W&B hyperparameters)?
2. **Run C's data:** 618 blocks, each row exactly twice across the two epochs, guard blocks per step.
   - Does the guard hold for epoch 2, where row indices repeat across steps but not within a step?
3. **Reward on base-style completions:** no `<think>`, so the whole completion is scored (the eval rule), and stop 105
   cuts fake turns. Is the correctness reward sensible? Are the format and turn-open fractions logged from step 1?
4. **Guard follow-ups:** `reached_production(archive, a)`, `layout_validated()` with siblings, `health_at_exit`, and the
   `layout_guard` decision in `failure_log`.
   - Can a sibling's validation wrongly protect a run with a different layout? A, B and C share the model, tokens and
     mapping.
5. **Capacity (already done with `capacity_handoff.py`, consistent):**
   - A: v5p-64 + `five:0-3`;
   - B: `three:0-2` + `two-20261016:0/1`;
   - C: `five:4`, `extra:0`, `two-20261021:0/1`.
   - One active placement per run; no claimed slot was moved.
