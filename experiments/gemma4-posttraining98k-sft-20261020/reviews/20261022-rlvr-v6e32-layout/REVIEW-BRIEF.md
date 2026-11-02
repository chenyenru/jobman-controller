# Quick read-only review, 2026-10-22: v6e-32 layout and parallel placement for the PostTraining9.8k RLVR runs A and B

**User request (relayed):** run RLVR A and B in parallel on the idle us-east5-b v6e-32s.
- Run A (SFT update 309, at step 49): prefers the us-east5-a v5p-64 and falls back to a v6e-32, resuming from committed
  checkpoint 45 on either.
- Run B (SFT update 103, 515 steps): starts now on a v6e-32, no longer queued behind A.
- The v6e-32 layout at 8,192 tokens is new and must be guarded.
- Hardware per step is recorded, because A and B may train on different hardware.

**Do not modify, run or launch anything.** No TPU, GCS, Jobman, systemd, W&B or network access, and no credential files.
Put the verdict first: are there blocking issues, yes or no? Then rank findings blocking / should-fix / nit, each with
file:line and a concrete failure scenario.

## Code
- Run dirs: `/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020` (A) and
  `.../pt98k-sft103-rlvr-beta0-20261020` (B). Shared files are byte-identical.
- Diffs in this directory: `layouts.diff`, `controller.diff`, `entry.diff`, and `make_plans.diff` (plans).
- Tests: `test_preflight.py`, `test_runtime.py` and `test_controller_recovery.py`, 56 per run directory, all passing.
- The entry's `validate_config` passes on CPU for run B's v6e-32 plan, checked against r1's resolved v6e-32 trainer
  config.
- Reference: r1/r2 trained on v6e-32 at 4,096 tokens with this mapping: `../../../grpo-gsm8k-20260912/rlzero-beta0-fp32-20261016/layouts.py` and `rlzero-beta0-fp32-r2-20261019/layouts.py`.
- Pinned dependencies: tunix c4ec573d (`git show c4ec573d:<path>` in `/home/rebecca/repo/sft-rl-code/third_party/tunix`), and
  MaxText `source.tar.gz` (extracted at `/tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/maxtext-src`).

## Check in particular
1. **v6e-32 layout:** FSDP8×CP2×TP2, micro 1 with accumulation 32, offload, rollout EP16×TP2, 4 sequences per attention
   group, KV 1,152 × 128-token blocks.
   - Is the KV arithmetic right: 4 groups × 4 × 8,448 ≤ 147,456?
   - Is the training-memory risk stated correctly? 4,096 tokens per chip per microstep, twice r1's.
   - Is a cross-topology restore from a v5p-64 (micro 4) checkpoint consistent? tunix iter_steps = train_steps ×
     accumulation, so the data fast-forward and DATA_ORDER_GUARD should hold.
   - Is anything else in the entry v5p-specific?
2. **Guard.** A worker failure (not maintenance or capacity loss) before the attempt's first new optimizer step disables
   the layout. With no enabled layout left the run is BLOCKED; progress validates the layout and records the HBM peak.
   - Can transient failures wrongly disable it?
   - Can it fail to trigger?
3. **Placement.** `candidates()` uses the run's board-assigned slots in layout-preference order; there is one active
   placement per run, `resolve()` sets TPU_ZONE, and `cloud()` lists each layout zone.
   - Are there races between A and B? They hold disjoint slots.
   - Is the queue gate removal clean (B's plan queue is None)?
4. **Hardware record:** `hardware_log` in the controller state; W&B config `hardware_by_attempt`; `accelerator` in the
   progress records; `audit/hbm.json`.
5. **Proposal, not implemented:** should B also be allowed the v5p-64 once A completes? Comment if you see an issue.
