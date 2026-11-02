# Quick read-only review: shared us-east5 TPU pool for the pt98k RLVR runs A/B/C (2026-10-22)

READ-ONLY. Do not modify files, run workloads, contact services, or open credential files. Static review only.

## User decision (relayed by the coordinating session)
- "a tpu doesn't have to be strictly assigned to a task. i want maximize throughput on the task for one region"
- Priority: "Run A first" (A > B > C). Growth: "Add v5p-32 and v6e-64 (Recommended)".
- Requirements: any of A/B/C may launch on any READY, verified-idle, unclaimed pool slot in us-east5 (pool.json members);
  at most one placement per run; never stop a running run to free a slice; priority A > B > C for a newly free slice;
  race-free across the three controllers (shared lock + waiting-intent records: a lower-priority run only claims when
  every higher-priority run is placed or not waiting); nominal owner per slot on the board/central config; guarded
  8192-token layouts for v5p-32 and v6e-64 (failure before the first step disables the layout); cross-topology restore
  keeps the restore identity checks.

## Files
- Controller (identical in all three run dirs): /home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020/controller.py
  (diff vs pre-pool: controller.diff here). Key functions: pool, pool_lock, write_intent, read_intents, units_alive,
  pool_choice (pure), candidates, reserved_elsewhere, launch, layouts_disabled, layout_validated, tick.
- Layouts: .../layouts.py (layouts.diff). Entry config checks: .../gemma_production_entry_20260919.py validate_config;
  kernel contract EP check: .../gemma_production_kernel_contract.py validate_effective.
- Plans: /home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020/make_plans.py (make_plans.diff); per-run plan.json.
- Pool definition: /home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020/pool.json
- Tests (all pass, 83 per run dir): test_controller_recovery.py, test_preflight.py (diffs here).
- Jobman claim implementation for reference: jobman.external.ExternalRuns.claim in the jobman-v4 venv
  (/home/rebecca/.venvs/jobman-v4/lib/python3*/site-packages/jobman/external.py).

## Design summary
- Placement decision per tick under fcntl pool.lock: write own intent {waiting, usable, skip}, read all intents, call
  pool_choice, publish target. Others' intents count only if recent (< 1800 s) and their unit is not inactive/failed.
  Higher-priority waiting untargeted runs are simulated taking their best usable unskipped free slot first.
- launch() runs outside pool.lock; the Jobman claim is made under the board request_lock and refused if any ACTIVE
  claim exists on the rid or for this experiment. Pool siblings' claims are never fenced as stale.
- A failed launch skips that slot for 600 s (published in the intent so siblings simulate correctly).
- Board assignments stay with the nominal owner; launch no longer appends pool rids to the run's assignment.
- Layout disables are shared with siblings when the layout fingerprint matches and no run validated the layout.

## Questions
1. Can two runs ever hold placements on one slot, or one run hold two placements?
2. Can priority be inverted in a way that matters (a lower run taking a slice a waiting higher run could use now)?
3. Starvation or deadlock: a dead/stuck controller, a busy-but-listed slot, disabled layouts, HELD/BLOCKED/COMPLETE runs.
4. Does anything here stop or disturb a running attempt (controller restarts happen at tick boundaries)?
5. v5p-32 (FSDP8xTP2, micro 2, KV 18,432x16, 16 seqs/group) and v6e-64 (FSDP16xCP2xTP2, micro 2, 3 seqs/group,
   KV 1,664x128): arithmetic, entry validate_config and kernel contract compatibility.
6. Cross-topology restore: tunix fast-forward uses train_steps x current grad accumulation (32 // micro);
   is the data position identical on v5p-32 (accumulation 16) and v6e-64 (accumulation 16)? Restore identity checks.
7. Anything that should block deployment (it is already deployed; runs are initializing on v6e-32s).

Answer with: "Blocking issues: yes/no", then numbered findings with file:line, severity, concrete failure scenario.
Keep it short.
