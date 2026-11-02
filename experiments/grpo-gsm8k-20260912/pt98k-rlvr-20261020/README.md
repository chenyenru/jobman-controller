# Gemma 4 26B-A4B · PostTraining9.8k SFT → RLVR (GRPO, β = 0) · 2026-10-20

The user asked for RLVR continuations of the PostTraining9.8k SFT whose SFT + RL prompts equal the SFT-only run's
618 × 32. That makes SFT and SFT→RL comparable at equal prompts seen.

| | Run A | Run B |
|---|---|---|
| Experiment | `gemma4-26b-a4b-pt98k-sft309-rlvr-beta0-20261020` | `gemma4-26b-a4b-pt98k-sft103-rlvr-beta0-20261020` |
| Run dir | `../pt98k-sft309-rlvr-beta0-20261020` | `../pt98k-sft103-rlvr-beta0-20261020` |
| Start | SFT update 309 = `regen309/checkpoints/618/model_params` | SFT update 103 = `regen309/checkpoints/206/model_params` |
| RL steps × 32 | 309 (the SFT's updates 310–618, i.e. epoch 2) | 515 (the SFT's updates 104–618) |
| Unit | `gemma4-pt98k-sft309-rlvr.service` | `gemma4-pt98k-sft103-rlvr.service` (queued until A completes) |
| W&B | `yec01764/gemma4-posttraining98k-sft/runs/gemma4-pt98k-sft309-rlvr-beta0-v5p64-r1` | `.../gemma4-pt98k-sft103-rlvr-beta0-v5p64-r1` |
| Checkpoints | `gs://rebecca_east5/gemma4-posttraining98k-rlvr/<job>/<job>/checkpoints/actor/<step>` | same layout |

## Prompt sequence (verified)

- `build_data.py` reproduces the SFT's row order: MaxText d1e1677e, streaming json, per-epoch
  `IterableDataset.shuffle` (seeds 42/43, buffer 9,888), `concatenate_datasets`, datasets 5.0.1.
  - It also checks that the 4-host round-robin split gives every 16-row microbatch exactly those rows.
  - It writes each run's parquet in RL step order. RL step k = the 32 rows of SFT update start + k.
- `verify_order.py` checks the order against what the SFT actually trained on (`data/order-verification.json`).
  - Every SFT microbatch logged `total_weights`. Subtracting the predicted completion tokens of its 16 rows leaves exactly
    131,072 (16 filler rows × 8192) on all 1,236 production microbatches and all 618 regen309 microbatches.
  - Swapped, shifted, reversed and random epoch-2 orders do not match.
- At runtime the entry disables the grain shuffle. A reward-hook guard (`DATA_ORDER_GUARD`) stops the run if a batch's
  `rl_step` differs from optimizer step + 1, or if its rows fall outside that step's SFT update.
- All prompts fit the 2,048-token prompt slot (max 1,836), so MaxText's long-prompt filter drops nothing
  (`data/prompt-lengths.json`).

## Recipe

The GSM8K SFT→RLVR β = 0 continuation (`../sft80-rlvr-beta0-v5p64-20261004`), with these changes. `test_preflight.py`
checks every other command argument against it:

- **Prompt:** the question verbatim in the SFT chat template, `<bos><|turn>user\n{q}<turn|>\n<|turn>model\n`, with no
  system prompt. All 9,888 render identically with the real tokenizer.
- **Tokens:** 8192 total = 2048-token prompt slot + 6144 generated. GSM8K used 4096 = 256 + 3840.
  - The SFT targets have completion median 489, p99 2,237 and max 8,140 tokens; 1 of 9,888 is longer than 6,144.
- **Reward:** `pt98k_reward.py`, maximum 1.1 as in GSM8K.
  - Correctness, 1.0: the eval's primary grader (`answers.py`, fe6cb885), with the same scored text as the eval (after the
    last `</think>`), against `reference_answer` or the unboxed `canonical_final_answer`.
  - Format, +0.1: the eval's `format_ok`, i.e. `<think>…</think>` followed by exactly one closed `\boxed{}`. This is the
    GSM8K exact-format 0.1 term applied to the 9.8k target format.
  - The SFT's own targets all score 1.1. Against `reference_answer` alone, 9,885 of 9,888 would score; the other 3 are the
    dataset's documented accepted alternatives (`data/sft-target-reward-check.json`). The eval uses `reference_answer`
    only, so the two definitions can differ on at most those 3 training rows.
- **Layout:** v5p-64, FSDP16 × TP2, train micro 4 (accumulation 8). That gives each shard 16K tokens per microstep, the
  same as the validated 8 × 4096.
- **KV cache:** 36,864 × 16-token blocks (589,824 tokens), enough for 4 attention groups × 16 × 8,448 tokens.
  - At max_model_len 8448, vLLM picks 16-token blocks here, unlike GSM8K's 256. The first attempt's 2,304 blocks
    therefore held only 36,864 tokens.
  - vLLM fits 49,937 blocks on this slice.
- **Schedule:** LR schedule over the run's own steps (309 or 515): 5e-7 cosine, 3% warmup, final 0.1.
- **Unchanged:** fp32 master weights, AdamW b2 0.99, 8 generations, T 0.9 / top-k 50 / top-p 0.95, stop ids [1,105,106],
  `num_iterations` 1 (rollout log-probs as the old policy), checkpoint every 5 steps.
- **Start checkpoints:** same 879-leaf `model_params` tree as the GSM8K SFT checkpoint the GSM8K RLVR loaded
  (`data/checkpoint-evidence/`). Both are committed.

## Launch (2026-10-21)

- **Hand-off:** user: "approved, take the v5p-64 and start both supervisors". Both units were started at 00:39 UTC.
  - The eval was PAUSED at ~00:41 and its claim closed at 00:44:28. The eval session then resumed it ACTIVE for its own
    capacity only.
  - `take_v5p64.py` moved the board assignment and central reservation to run A (backups in this directory).
- **Attempt `380113789447`** (00:44 → 02:00) validated the pipeline:
  - **Load and config:** SFT update 309 loaded, the config guard passed, and the weight transfer was strict (657
    parameters).
  - **Rollouts, first 128:** all start with `<think>`, 126 boxed, 51 correct (1.1), 75 format-only, 2 at the 6,144 cap;
    median 517 tokens.
  - **Data order:** `GRPO_DATA_ORDER_VERIFIED rl_step=1 rows=32`.
  - **Training:** fits at 8,192 tokens (peak in the memory diagnostics 18.5 GB of 95.7 GB per chip). Step 1 took
    ~16 min, rollouts included.
  - **W&B:** verified via the API.
- **Stopped deliberately at step 1** to relaunch with two fixes (`../pt98k-sft309-rlvr-beta0-20261020/restart-20261021-kvfix.json`):
  - the KV cache above;
  - the reward strips a trailing `<turn|>`/`<|turn>`/`<eos>` before scoring, because the eval's text has none.
  - Step 1 was lost: there is no checkpoint before step 5.
- **Controller fix:** the failure-path stop now tolerates a slow host. A 90 s stop had raised a CONTROLLER_ERROR
  before recovery resumed on the next loop.

## State at hand-off (2026-10-20 ~22:20 UTC)

- **Done:**
  - Data built and verified; code, plans and units written.
  - Preflight passed 13/13 in both run dirs.
  - Both experiments registered on the board and in Jobman as ACTIVE (`register.py`; board backup
    `control-board.before-register-*.yaml`).
- **Not done (blocked):** the permission classifier denied three steps:
  1. `take_v5p64.py`: move the v5p-64 board assignment and central reservation from the eval (running there since 21:50) to
     run A, with backups.
  2. Starting the two units.
  3. Even a preflight rerun.
- **Still to do, in order:**
  1. The eval releases the v5p-64. Its current job is base step-0 held-out 0–15, which the eval's planned v6e-32 probe needs,
     so letting that job finish first is worthwhile.
  2. Run `take_v5p64.py`.
  3. Start both units:
     - run A launches once all 8 hosts are idle;
     - run B waits for A's `completion.json`, then moves the v5p-64 to itself.
- **Retention: the user chose a rule on 2026-10-20, relayed by the SFT session.** The rule is "Latest 3 + every 50th".
  - Keep the latest 3 checkpoints, every 50th step, the final step, and anything restore-verified or pinned. That is about
    9 per run, ~2.3 TiB (~$1.6/day); with run A's kept set held while B runs, the peak is ~4 TiB (~$2.8/day).
  - Delete only after a newer checkpoint has committed, and log every deletion. This is a user-approved exception to
    AGENTS.md's keep-all-unverified rule, for these two runs only.
  - Not implemented yet. The permission classifier blocked the controller change that adds automated GCS deletion
    ("Cloud Storage Mass Delete"), so I reverted it. The controllers as written delete nothing and flag more than 6
    checkpoints.
  - Implementing the rule needs the user to allow deletion of superseded checkpoint folders under
    `gs://rebecca_east5/gemma4-posttraining98k-rlvr/`.
  - The rule is also not yet recorded in the Jobman notes or in `plan.json`.

## 2026-10-21 17:25 UTC: run A held for review fixes
The user said "do 1 and 3", meaning hold run A's restart until the RLVR session fixes the restore issues found by the
Codex and Fable reviews (`/home/rebecca/gemma4-posttraining98k-sft-20261020/reviews/20261021-code-review/`).
- Run A was PENDING_CAPACITY at step 49 after a preemption, with no attempt, claim or TPU. It resumes from committed
  checkpoint 45.
- `gemma4-pt98k-sft309-rlvr.service` is stopped and disabled. Jobman lifecycle is PAUSED with a note. State backup:
  `controller-state.before-review-hold-20261021.json`.
- Run B's controller still waits for A's `completion.json`.
- The v5p-64 board assignment stays with run A. Re-enable the unit after the fixes.

## 2026-10-21: review fixes (shared code, runs A and B)
Asked by the coordinating session, user-approved ("do 1 and 3"). Semantics unchanged: recipe, data order, reward values,
batch and precision. All 9,888 SFT targets still score 1.1.
1. **Restored policy in vLLM** (Codex blocking #2).
   - After a restore, the entry syncs the restored actor into vLLM once, before the first rollout, without counting a step
     (`pt98k_runtime.sync_restored_policy`, wrapped around `RLLearner.__init__`).
   - It writes `<job>.worker-<w>.audit/restore.json`: optimizer step, data position, actor fingerprint, and whether
     tunix's own path was active. It also prints `GRPO_RESTORE`.
   - **r1 was not affected.** Its first audited rollouts after the restores at steps 100, 175 and 195 (per-attempt files in
     `gs://.../gemma4-grpo-rlzero-beta0-fp32-20261016-r1/rollouts/`) have reward 0.87–0.93 and format ~1.0. Base step 1 had
     0.61 / 0.086.
   - That fits tunix c4ec573d: with `rl_offload_to_cpu`, `RLCluster.__init__` offloads the actor after the trainer restore,
     and `_update_models_sharing_weights` pushes it to a rollout that shares the actor's backbone. The new sync does not
     rely on that path.
2. **Same-name replacement TPU** (Codex #3). A successful describe with a different instance ID retires the attempt and
   closes its claim (not counted as a failure).
3. **Peer stops** (Codex #4). `stop_workers` confirms every unit is inactive/failed. Until it does, the attempt stays in
   STOPPING_WORKERS and the stops are retried; no relaunch.
4. **Lifecycle** (Codex #5). Jobman's lifecycle is read before placement and the queue hand-off, and again before the
   claim. PAUSED/COMPLETED/ABANDONED hold the run (HELD); launch never sets ACTIVE.
5. **Data-order guard** (Codex SF#1, Fable S5).
   - Each step must hold its SFT update's 32 rows × exactly 8 samples (`pt98k_runtime.DataOrderGuard`), checked again
     after the optimizer advances.
   - A guard failure sets `blocked` in controller-state.json (phase BLOCKED) instead of retrying. Clear it by hand after
     fixing.
6. **Restore identity** (Codex SF#2). Restore verification uses the worker's `restore.json`, never the controller's
   estimate (`restore_step_estimate`).
7. **Reward grader** (Codex SF#5, Fable N9, S4).
   - Loading answers.py and its integrity check fail loudly.
   - Per-answer grader errors still score 0 but are counted. Each call prints `GRPO_REWARD_STATS` with correct, parse
     failures, grader errors, and `ended_at_turn_open`: the rollouts whose scored text equals the eval's turn-cut text.
8. **Small items.**
   - N6: a status-file fallback when `systemctl show` fails, and stops catch every error.
   - N8: GRPO_KV_CAPACITY appears in the failure diagnosis.
   - N7: the cadence tradeoff is in plan durability. Every 5 steps is ~31 min at ~6.2 min/step vs the 15-min target;
     unchanged without the user.
   - The queue hand-off and `take_v5p64.py` change the central config under the board lock, only from the expected owner.
- **Tests:** 31 per run directory (`test_preflight.py` 13, `test_runtime.py` 10, `test_controller_recovery.py` 8), all pass.
- **Re-review:** read-only, by Fable and Codex. Brief and diffs:
  `/home/rebecca/gemma4-posttraining98k-sft-20261020/reviews/20261021-rlvr-fixes-rereview/`.

### Second round: Fable and Codex re-reviews of the fixes
Briefs and reports: `/home/rebecca/gemma4-posttraining98k-sft-20261020/reviews/20261021-rlvr-fixes-rereview/` and
`.../20261021-rlvr-fixes-confirm/`. Fable found no blocking issues; Codex found three. Both traced the tunix offload/sharing
path and confirmed that the original stale-vLLM finding does not apply here, which matches r1's rollout evidence.
- **Final checkpoint without metadata** (Codex #1). Tunix's forced final save carries no `global_step`, so the guard
  tolerates a mismatch only for a terminal restore (`optimizer_step >= total_steps`). Any other mismatch raises
  RESTORE_GUARD (Fable S3).
- **Completing from a terminal restore** (Codex #2). The entry writes progress (phase RESTORED) at learner init. The
  controller completes when the worker restored the final step and the final checkpoint is committed, without needing
  another update.
- **Restore check across restarts** (Codex #3, Fable S2). The restore record is validated on every observation until the
  ACCEPTED/BLOCK decision is saved. A restore below the latest committed checkpoint blocks with the lost-step count.
- **Blocks persist** (Codex #4). The decision is saved as `blocked` before any cleanup, so infrastructure loss or a
  controller restart cannot turn it into a relaunch. Guard markers are checked before the maintenance branch.
- **Evidence collection** (Codex #5, Fable S1). Both guards write an attempt-tagged `audit/guard-failure.json` before
  raising, and the whole archived log is scanned. Failed log copies are retried for up to 3 ticks.
- **Unseen steps** (Codex #6). `assert_advanced(before, after)` around each update requires every completed step to have
  its exact batch, including steps never observed.
- **Nits** (Codex #7, Fable N1–N5). Docs now describe the explicit sync as protection. A describe without an id is not a
  replacement, the fingerprint is non-fatal, stale status keys are cleared, and `audit/reward-stats.jsonl` is written.
- **Tests:** 45 per run directory, all pass.

## 2026-10-21 ~21:10 UTC: checkpoint retention enabled
The user approved deletes in this session: "i allow deletes under gs://rebecca_east5/gemma4-posttraining98k-rlvr/". This
is the 2026-10-20 rule "Latest 3 + every 50th", an exception to AGENTS.md's keep-all-unverified for runs A and B only.
- **When it runs:** `controller.apply_retention` runs after each newly committed checkpoint.
- **What it keeps:** the latest 3 committed checkpoints, every 50th step, the final step, restore-verified and pinned
  checkpoints, and the live attempt's restore point.
- **What it deletes:** only older checkpoints of this run, at most 3 per tick.
- **How it deletes:**
  - a scope guard limits it to `<job>/checkpoints/actor/<step>/` under the approved prefix;
  - it re-checks that the newer checkpoint is still committed;
  - it deletes `_CHECKPOINT_METADATA` first, then the folder's objects (one prefix listing per folder), then checks the
    folder is empty;
  - every deletion is logged in `<run dir>/checkpoint-deletions.jsonl`.
- **First deletions:** at run A's resume, steps 5–30 (~1.5 TiB, ~$1.00/day). Steps 35, 40 and 45 are kept; 45 is the
  resume point.
- **Expected peak:** about 9 checkpoints per run (~2.3 TiB, ~$1.6/day).
- **Recorded in:** `plan.json` (durability.retention) and the Jobman notes.
- **Tests:** 53 per run directory, all pass. The new ones cover the keep/delete selection, pins, the restore point, the
  per-tick cap, policy off, scope guards, delete order and the log.

## 2026-10-22: both runs in parallel on v6e-32 (user: "Both runs, in parallel")
- **Capacity**, moved by the coordinating session with `capacity_handoff.py`:
  - run A keeps the v5p-64 and gains `us-east5-v6e32-five-20260914:0-4` and `us-east5-b-v6e32-extra-20260915:0`;
  - run B gets `us-east5-b-v6e32-three-20261020:0-2`, `us-east5-b-v6e32-two-20261016:0/1` and
    `us-east5-b-v6e32-two-20261021:0/1`.
  - At most one active placement per run; the other slots are preemption fallbacks.
- **Placement:** run A prefers the v5p-64 and falls back to v6e-32, resuming from its latest committed checkpoint on either
  (a cross-topology restore). Run B is no longer queued behind A: it runs on v6e-32 only. Allowing B the v5p-64 once A
  completes is proposed, not enabled.
- **v6e-32 layout** (`layouts.py`, guarded through `unvalidated_layouts`):
  - the RL-Zero runs' validated FSDP8×CP2×TP2 mapping;
  - micro 1, accumulation 32 (32 × 8 per step unchanged), offload, rollout EP16×TP2, 4 sequences per group;
  - KV 1,152 × 128-token blocks (147,456 tokens ≥ 4 × 4 × 8,448).
  - **Risk:** 4,096 tokens per chip per microstep, twice r1's 2,048 at 4,096 tokens.
  - **Guard:** a worker failure before an attempt's first new optimizer step disables the layout; run B, with no other
    layout, would then be BLOCKED. The first new step validates it and records the HBM peak (`validated_layouts`).
- **Hardware is disclosed: A and B may train on different hardware.**
  - `hardware_log` in each `controller-state.json` records each attempt's TPU, first new step, last step and HBM peak.
  - W&B config `hardware_by_attempt`.
  - Each progress record carries `accelerator`; `audit/hbm.json` is written per update.
  - A v5p-64 and a v6e-32 should give the same samples' distribution; only throughput and numerics may differ.
- **First launches:** both started at 10:05 UTC on the new code, before the read-only Fable/Codex layout review returned.
  - Run A: attempt 4e57a9d769e2 on `five:3`, restoring checkpoint 45.
  - Run B: attempt a4683ff816be on `three:0`, from SFT update 103.
- **Tests:** 56 per run directory, all pass.
- **Codex layout review** (`reviews/20261022-rlvr-v6e32-layout/review-codex.log`) found one blocking issue, fixed at 10:10 UTC:
  - `status()`'s stale-key cleanup deleted the persistent `disabled_layouts` record, so the guard could not hold. The
    display key is now `layouts_off`.
  - A test runs the real `status()` through a failure, later ticks and status updates.
  - Should-fix, applied: only a failure after `GRPO_PHASE=STARTING_PRODUCTION` counts against the layout. Host setup
    failures do not.
  - Nit, applied: `first_new_step` = restored step + 1.
  - Verified correct: the layout and KV arithmetic, the cross-topology data position (45 × 8 × 4 = 45 × 32 × 1 = 1,440
    prompts), placement, queue removal and hardware records.
  - Controllers restarted on the fix while both attempts kept running. Tests: 58 per run directory.

## 2026-10-22: run C, RL-Zero from the base (user: "New 9.8k RL-Zero run C")
The 0 + 618 arm of the equal-prompts design. The four arms are SFT-only 618, A 309 + 309, B 103 + 515 and C 0 + 618.

| | Run C |
|---|---|
| Experiment | `gemma4-26b-a4b-pt98k-base-rlvr-beta0-20261022` |
| Run dir and unit | `../pt98k-base-rlvr-beta0-20261022`, `gemma4-pt98k-base-rlvr.service` |
| Start | The base the SFT started from: `gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items` (the path the GSM8K RL-Zero runs loaded; commit marker `0/_CHECKPOINT_METADATA`). Fresh optimizer |
| Data | RL step k = the 32 rows of SFT update k, k = 1..618 (both epochs; every row twice). `data/C/`, guarded per step |
| Recipe and reward | Identical to A/B. LR schedule over 618 steps |
| Placement | us-east5-b v6e-32 only (guarded layout). Slots `five:4`, `extra:0`, `two-20261021:0/1` |

- **Base-format caveat:** the base starts with no `<think>` format (eval: 0/445 format-ok) and often opens a fake
  `<|turn>`, which stop 105 cuts.
  - Early rewards are therefore correctness only: the whole completion is scored, as the eval does.
  - `GRPO_REWARD_STATS` logs `format_ok`, `has_think_close` and `ended_at_turn_open` per reward call from step 1.
  - Worker 0 also writes them to `audit/reward-stats.jsonl`.
- **Guard follow-ups** (Fable layout review, applied to all runs):
  - an unhealthy node at exit never disables a layout;
  - the worker's restore record proves the training program started when logs are lost;
  - a layout validated by a sibling run (A, B or C) counts as validated;
  - each failure records its `layout_guard` decision.
- **Capacity:** re-split with `capacity_handoff.py`; the board and central reservations agree. A: v5p-64 + `five:0-3`;
  B: `three:0-2` + `two-20261016:0/1`; C as above.
- **Tests:** 62 per run directory (A, B, C), all pass. Run C's `validate_config` passes on CPU.

## 2026-10-22 ~11:00 UTC: shared us-east5 TPU pool (A > B > C)

User (relayed by the coordinating session): "a tpu doesn't have to be strictly assigned to a task. i want maximize
throughput on the task for one region"; priority "Run A first"; growth "Add v5p-32 and v6e-64 (Recommended)".

- **Pool:** `pool.json`, 16 us-east5 slots: the 13 v6e-32s, the v5p-64 `east5-v5p64-extra-20260915:0`, the v5p-32
  `east5-v5p32-extra-20260915:0` (from the COMPLETED SFT eval) and the v6e-64 `us-east5-b-v6e64-one-20261012:0` (from the
  PAUSED RL-Zero r2, which needs capacity whenever it resumes; noted in its Jobman record). europe-west4 is excluded.
- **Ownership:** every slot keeps one nominal owner run on the board and in the central reservation, so other
  experiments stay off it. The v5p-32 and v6e-64 moved to A with `capacity_handoff.py` (journals in
  `/home/rebecca/controller/capacity-handoff/journal/`); B and C keep their slots. Any pool run may claim any pool slot:
  the Jobman claim names the run that trains there, and a placement no longer adds the slot to the run's board
  assignment. The board's compatible accelerators of A, B and C list all four types.
- **Placement (controller `tick`):** under `pool.lock` each run publishes `pool-state/<run>.json` (`waiting`, `placed`,
  `target`, `usable` layouts, `skip`), then `pool_choice` picks its slot, in the order v5p-64 > v6e-64 > v6e-32 > v5p-32.
  - A lower-priority run claims only when every live higher-priority run is placed or not waiting. "Live" means the
    intent is under 30 min old and the unit is not `inactive`/`failed`.
  - A higher run mid-launch, or one that could use any free slot, holds the lower runs back. A READY slot may turn out
    busy, so priority must survive a failed launch (Codex pool review).
  - A higher run that can use none of the free slots does not hold them back, so no capacity is stranded.
  - A HELD, BLOCKED or COMPLETE run publishes not-waiting.
  - A failed launch skips that slot for 10 min.
  - The Jobman claim, under the board lock, still refuses any slot with an active claim.
  - A run with no attempt closes its own leftover or orphaned claims. Pool siblings' claims are never fenced.
  - At most one placement per run; nothing preempts a running run.
  - Before r2 resumes on the v6e-64, hand the slot back to r2 with `capacity_handoff.py`.
- **Layouts (guarded, like v6e-32):**
  - v5p-32: FSDP8xTP2, micro 2 (accumulation 16), 16 sequences per attention group, KV 18,432 x 16-token blocks.
  - v6e-64: FSDP16xCP2xTP2, micro 2 (accumulation 16), 3 sequences per group (2,112 blocks for 4 would exceed the
    1,827 vLLM measured on that slice), KV 1,664 x 128.
  - A pre-step failure on a layout is shared with the sibling runs when the layout fingerprint is identical and no
    run has validated it, so one failure costs one attempt, not three.
  - Data resume is topology-independent: tunix fast-forwards train_steps x current accumulation = 32 prompts per step.
- **Tests:** 85 per run directory, all pass, including contention with A/B/C waiting and 1 or 2 free slices, priority,
  busy-listed slots, stale or dead intents, skips, sibling claims and orphan claims. Reviews are in
  `/home/rebecca/gemma4-posttraining98k-sft-20261020/reviews/20261022-rlvr-pool/`.

## 2026-10-22 11:12 UTC: restore-guard fingerprint aborted run B's first attempt (fixed 11:28)

- **What:** B's attempt `a4683ff816be` (fresh start, v6e-32 `three:0`) aborted on every host at learner init, before
  any rollout, with SIGABRT:
  `Host offloaded collective custom call 'MegaScaleCollectiveOutputStart' only works in multi slice environment`.
- **Cause:** the restore-guard `fingerprint()` in the entry ran `float(jnp.sum(x.astype(float32)))` over actor
  parameters that tunix had just offloaded to pinned host memory. XLA compiled that reduction as a host-offloaded
  program with a cross-device collective, which a single-slice TPU cannot run.
  - It is code from the 10-21 review fixes and had never run in production. It would hit every layout, the v5p-64
    included.
  - It says nothing about the v6e-32 layout. The memory at the crash was 17.6 of 31.2 GiB per chip after Adam init.
- **Fix:** entry `fedc5092c73c` computes the fingerprint with numpy from this host's first local shard of four leaves,
  so no XLA program runs.
  - The explicit restored-policy sync is unchanged. It makes the same `rollout.update_params` call on host-resident
    params that tunix's own init makes (`rl_cluster.py:605-607`), which ran fine in B just before the crash.
- **Controller (shared):**
  - (a) `code_failure()`: a fatal stack through `sync_restored_policy`/`restored_policy` is classified as a
    restore-guard code failure, never a layout failure. B's and C's v6e-32 is not disabled.
  - (b) The worker probe reports `child_dead` when the wrapper's unit is active but its training process is gone (the
    wrapper waits for an EOF that vLLM's subprocesses never send). Such a worker counts as exited, so the usual
    confirm → stop → archive → recover path runs.
  - Tests: 87 per run directory.
- C runs the old entry in its current attempt and will crash the same way. Its retry stages the fixed entry. The pool
  then places A first (A > B > C) on the freed slices.

## 2026-10-22 ~12:45 UTC: cold-start cut (user: "yes, pursue the cold-start cut")

Goal: launch → first optimizer step well inside today's 26–69 min spot slice lifetimes.

**Baseline**, from B attempt `a4683ff816be` on a fresh v6e-32, about 65 min to learner init:

| Time (UTC) | Stage |
|---|---|
| 10:05 → 10:07 | Staging |
| 10:07–10:21 | Actor bounded init, 121 groups × full-initializer trace and compile |
| 10:21–10:35 | Reference init, same 121 groups |
| 10:36–11:06 | vLLM-side model init, 62 groups, silent (`load_format=dummy`) |
| 11:06–11:12 | vLLM warm-up compile, 311 s |
| 11:12 | Adam init |

The local per-attempt JAX cache dies with each spot VM.

**Lever 1 — fast init** (`gemma_bounded_init.py`). Expected about −56 min. Zeros replace random values only for
`nnx.Param` leaves that are provably replaced before use:
- `from_pretrained` with `load_parameters_path`: MaxText deletes every weight-like leaf and restores it from the
  checkpoint.
- The vLLM adapter's dummy load: `layers_N` Params, exactly the set the direct-sync coverage check enforces at the first
  sync, which runs before any rollout.

Everything else stays on the unchanged exact path, which re-traces the full initializer with the same RNG sequence:
RNG state, caches, embeddings and other non-layer rollout params. Semantics are unchanged. Real JAX/Flax CPU tests are
in `tests/test_fast_init.py`.

**Lever 2 — regional compile cache** (`compile_cache.py` plus the controller).
- **Publish:** after an attempt's 2nd new step, in a background thread. The host whose cache grew (JAX process 0, the
  only writer) creates `gs://rebecca_east5/gemma4-posttraining98k-rlvr/compile-cache/<key>/<run>.tar` once
  (`if_generation_match=0`, sha256 in the metadata).
- **Key:** code shas, recipe args without per-run IDs, accelerator and layout fingerprint, fixed at launch.
- **Choice at launch:** one artifact for all workers — this run's own, else a sibling's under the same key — found by
  direct `get_blob` reads, never a listing.
- **Restore:** every worker runs `compile_cache.py prepare` before the ready barrier. It prunes old attempt caches,
  checks region, then downloads that exact generation and verifies size and sha256. Otherwise it exits 86 before any
  JAX collective.
- **Failures:** an integrity failure marks the key bad; I/O failures do so only on repeat. A cache failure is never a
  layout failure.
- **Correctness:** JAX keys every entry by HLO, compile options, flags, platform and topology, so a mismatch is a miss.
- **GCS cost:** 1 Class A write per (key, run) and 3 metadata reads per launch.

**Reviews:** Codex (2 blocking items) and Fable (no blockers), all resolved. See
`reviews/20261022-rlvr-coldstart/DISPOSITION.md`.

**Deployed:** entry `8714c041b519`; controllers A `b6080fce392a`, B `524041eb1722`, C `7b289a92ebd9`. The attempts
started at 12:17–12:25 run the old code and are the measured "before"; the first post-deploy attempt is the "after".

## 2026-10-22 13:42–15:17 UTC: v6e-32 at 8192 fixed, cold start measured

- **v6e-32 OOM.** A `b273233167df` restored 45 and finished its first rollout, then the first accumulation microstep
  failed: `jit_accumulate` needed 19.56G with 16.51G free. B and C failed identically.
  - Resident at the update: actor 3.2 + grad accumulator 3.2 + Adam 6.33 + ~2 GB.
  - Remat is already full and micro is already 1, so neither could be reduced further.
- **Fix.** `offload_optimizer_for_accumulate`, set on the v6e layouts. `gemma_split_train_step.move_optimizer` keeps
  the fp32 Adam moments in pinned host memory during the microsteps and moves them back right before `apply_updates`.
  Values and programs are identical (bit-identical CPU test), at a cost of two transfers per global step.
  - Recovery runs at `sync_weights`: tunix calls `update_actor` once per microbatch, so per-call recovery had added
    ~9 s per microbatch.
  - A changed layout lifts its own stale disable.
- **Validated on TPU.** B `7b480c0ba437` reached step 1 at 15:12:48 (v6e-32 fp `db7345d4395e68a7`, HBM peak
  19.39/31.24 GiB). A `e6b46d4cfb20` reached step 46 at ~15:15, so the cross-topology restore of v5p-64 checkpoint 45
  is restore-verified.
- **No reference model at β = 0.** MaxText built one unconditionally, but tunix computes reference log-probs only when
  β ≠ 0. It held ~3.2 GiB/chip of host memory and never any HBM at the update.
- **Rollout fast init.** Engaged only from 14:48: vLLM instantiates the installed plugin `maxtext_vllm_adapter`, so
  `install_rollout()` now patches that class too.
- **Cold start, launch → learner-ready** (`data/cold-start-measurements.json`):

  | Code | Run / attempt | Minutes | Breakdown |
  |---|---|---|---|
  | Before | A `b273233167df` | 67.6 | inits 14.0 + 14.4 + 28.9, warm-up 5.7 |
  | 14:12 code | A `e6b46d4cfb20` | 37.5 | actor 0.13, no reference, vLLM still exact 28.8, warm-up 5.4 cold |

  The full path (vLLM fast init, then a warm compile cache) applies from the next launch.
- **Full fast path, measured** (C `45f7d01b9ded`, fresh v6e-32, cold compile cache, entry `73983350cfdf`): launch
  15:20:04 → learner-ready 15:29:44, **9.7 min** (was 67.6).

  | Stage | Minutes |
  |---|---|
  | Staging | 2.2 |
  | Actor fast init | 0.14 |
  | Load + vLLM start | 0.6 |
  | vLLM fast init (`zero_filled=655`, 17 s; coverage check passed with 655 params) | 0.28 |
  | vLLM warm-up, cold cache | 5.4 |
  | Adam / sync / KV | 0.5 |

  The vLLM warm-up is now the largest stage, and the compile-cache restore targets it. The first artifact is
  `compile-cache/2bfe14d7…/B.tar` (735 MB, 79 entries, from worker 0 = JAX process 0, B step 2), keyed to the 14:12
  code. The current key `d482f0f7…` is published at C's step 2.
- **Validated layouts as of 17:07 UTC:**

  | Layout | Validated by | Restore | HBM peak (GiB) |
  |---|---|---|---|
  | v6e-32 | B step 1; A step 46 | A from 45 | 28.23 / 31.24 |
  | v5p-32 | A step 46 | A from 45, microbatches 720 = 45 × 16 | 55.75 / 95.73 |
  | v5p-64 | earlier; B step 6 | B from 5, microbatches 40 = 5 × 8 | — |

  v6e-64 is still unvalidated. Checkpoint 45 has resumed on v6e-32 and v5p-32, and B's checkpoint 5 on v5p-64, all
  with exact data positions.
- **16:22–16:28:** all three v6e-32 slices were reclaimed together.
  - B relaunched from checkpoint 5 on the v5p-64. The question of restarting it for the step-end fix became moot.
  - A relaunched from 45 on the v5p-32, losing steps 46–49.
  - C restarts from step 0 when capacity returns.
- **Cold vLLM warm-up on v5p:** 9–10 min, against 5.4 on v6e-32. That is where the compile cache helps most.
- **Warm compile cache, measured** (C `3cb467df4ab4`, v6e-32 `five:4`, restoring A's artifact `d482f0f7…/A.tar`):
  launch 17:24:10 → learner-ready 17:29:02, **4.9 min**.
  - All 8 workers restored the same generation in 3.4–5.7 s each.
  - The vLLM warm-up took 56 s instead of 324 s cold.

  **Cold-start summary on v6e-32:**

  | Path | Minutes |
  |---|---|
  | Before | 67.6 |
  | Full fast path, cold cache | 9.7 |
  | Full fast path, warm cache | 4.9 |
- **20:00 UTC.** The user chose a restart at the next checkpoint. It was moot: A and B had already relaunched on the
  fixed code at 16:28.
  - Cold starts on v5p with a cold cache: B (v5p-64) 15.2 min and A (v5p-32) 15.3 min. The vLLM warm-up accounts for
    10.7 and 9.5 of those.
  - Step times: A on v5p-32 ~12.2 min, B on v5p-64 ~7.1 min.
  - Compile-cache artifacts exist for v6e-32, v5p-32 and v5p-64.
  - **Open issue, needs the user's decision:** run C cannot reach its first checkpoint (step 5, about 4 h of base-model
    steps at ~48 min each) inside the spot lifetimes. The 5-step cadence also misses AGENTS.md's ≤15-min durable-loss
    target. A per-step (or per-2-step) cadence was proposed to the coordinating session.
- **21:42 UTC: the OpenR1-Math SFT joined the pool at top priority** (user: "Join pool first (SFT > A > B > C)").
  - `pool.json` priority is now `[SFT, A, B, C]`, and `runs.SFT` names
    `gemma4-26b-a4b-openr1-math-sft-20261022`, unit `gemma4-openr1-math-sft-supervisor.service`, accelerators
    v5p-64/v5p-32/v6e-32.
  - The external supervisor (owner session `local_734a918b`) follows the same `pool.lock` and `pool-state/SFT.json`
    protocol and runs `pool_choice()` verbatim.
  - The RLVR controllers needed no code change. They hold back any slot the SFT is waiting for and could use, never
    fence its claims, and ignore its intent if its unit stops or the intent goes stale.
  - Board ownership stays nominal; nothing moves per placement.
  - Controllers A `d6b06622f849`, B `8d880f4b82ae`, C `e493128a0c52`.
  - The first SFT intent was waiting at 21:42:00.
- **22:06 UTC: per-run checkpoint cadence deployed** (user: "Per-run to meet 15 min (Recommended)").
  - Cadence: A every step, B every 2 steps, C every step; was every 5.
  - Retention now keeps only the two newest restore-verified checkpoints (user: "Yes, latest two verified").
  - Checkpoints from the old cadence stay visible to restore and retention.
  - The compile-cache key ignores checkpoint cadence, so the warm caches survive.
  - New planned relaunch via `relaunch-request.json`. It stops a run only at an exact committed-checkpoint microbatch
    boundary on every worker, within a deadline on the worker clock. Each host freezes its unit's processes with a
    deadline-checked SIGSTOP and then stops them. It is re-validated on every dispatch, and a possible freeze is never
    left behind.
  - Reviews: Codex rounds 1–10 (no blockers in round 10) and Fable (no blockers). See
    `reviews/20261022-rlvr-checkpoint-cadence/`.
  - Controllers A `28d76a5fc82f`, B `e288b697dbe1`, C `0cf5a8950701`; 137 tests per run.
  - A and C (pending) get the new cadence at their next launch. B (step 53, v5p-64, launched on the 5-step cadence) is
    not relaunched: with the SFT at top priority, relaunching would hand the v5p-64 to the waiting SFT. That needs the
    user's call.
- **2026-10-23 01:02 UTC: first per-step save**, A step 61 on v6e-32, attempt `0e0e080e9d40` (launched 00:46:33,
  restored from 60).
  - Save timing: 6.4 s blocking (device-to-host) plus 29.8 s background commit, finalized on all hosts 33.8 s after
    the start, about 1% of a ~10-minute step.
  - Recorded in plan.json (`durability.save_interval.measured_save_seconds`) and A's Jobman note.
  - B was preempted at step 71 (checkpoint 70 kept, 1 step lost) and relaunches on every-2-step saves.
  - C is still waiting for a slice.
