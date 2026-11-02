# RL-Zero GSM8K GRPO with KL off (beta=0), replicate r2 · us-east5-a v5p-64 · 2026-10-19

User 2026-10-19: "run KL-off R1-Zero training on v5p-64 also" -> us-east5-a v5p-64, "Second, independent run" -> "Preempt DeepScaleR now".
- Experiment `gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-r2-20261019`, job / W&B `gemma4-grpo-rlzero-beta0-fp32-r2-20261019`,
  unit `gemma-grpo-rlzero-beta0-fp32-r2.service`, output `gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-grpo-rlzero-beta0-fp32-r2-20261019`.
- Identical recipe, seed, entry, layouts and controller to `../rlzero-beta0-fp32-20261016` (preflight asserts byte equality); v5p-64 only
  (micro 8, FSDP16xTP2). Checkpoints every 5 steps, keep 2. Preflight 18/18.
- Hand-off (`handoff_20261019.py`): DeepScaleR was stopped with its own `launch.py stop` at 02:15 UTC (claim closed; durable step 136;
  state backup `launch-state.before-20261019-preempt-for-rlzero-r2.json`). The v5p-64 moved in three places: board assignment,
  central `capacity_reservations` (config backup `config.before-20261019-preempt-for-rlzero-r2.json`) and DeepScaleR's own target,
  which is now its v6e-32 slot `us-east5-v6e32-five-20260914:3`. Its supervisor restarted and waits for its v6e-32s.
- 02:16 UTC: the v5p-64 node was reclaimed by Google (queued resource SUSPENDING, VM deleted) one minute after the hand-off, before
  this run could launch. The replacement `rebecca-jobman-east5-v5p64-extra-202609-raed0ea6c4a6496c8ead2` is WAITING_FOR_RESOURCES.
  The reservation and board assignment follow the resource ID, so this run launches when it is READY and idle.
- 2026-10-19 ~02:40 UTC (user: "try to utilize the v6e-32 available. also, there's another v5p-32 available"): r2 may also use a v6e-32
  (the proven layout r1 also has: micro 1, FSDP8xCP2xTP2). Both `us-east5-b-v6e32-two-20261016` slots moved r1 -> r2
  (`reassign_v6e32_20261019.py`); r1 keeps the v5p-32 it trains on and the v6e-64. r2 launched on the READY two:0 v6e-32
  (`...-r0ea4dfcd06ccf2343219`). Both controllers restarted on current code; r1 kept training (step 3). The other READY v5p-32s in
  us-east5-a are `tpuswarm-*` (not rebecca's) and were not used.
- 2026-10-19 ~05:30 UTC (user: "in this case where the other run is stopped, v6e-32 should resume the first run because that first run
  has more progress"): slice priority between r1 and r2 (`../kloff_priority.py`, hooks in the identical `controller.py`; backup
  `controller.py.before-priority`). The run with more measured optimizer steps (tie: r1) leads. While the leader waits:
  - it may take a slice assigned or reserved to the other run, if its layouts support that TPU type; the assignment moves with the claim;
  - the other run does not launch on that TPU type;
  - if the other run is training on such a slice, it hands the slice over at a safe point: before its first new step, or right
    after a committed checkpoint (metadata read of actor/<step>). No completed step is lost.
  Other experiments' slices are unaffected. Both controllers restarted on the new code (fingerprints = disk); tests pass.
  At the change: r1 step 16 (checkpoint 15), r2 step 5 (checkpoint 5). r2's 05:05 v6e-32 was preempted by maintenance before restoring.
- 2026-10-20 00:51 UTC: fix. `regional_plan.resolve` rebuilds the worker plan from the last attempt's resolved plan, so its
  `capacity_policy` predated the v6e-64 addition. The worker's `layouts.py` therefore refused the 10-19 11:44 v6e-64 attempt with "Unsupported
  production placement", and the guard disabled v6e-64. That was a plan-propagation bug, not a layout failure. The controller now always
  carries the current `capacity_policy`/`layouts` into the resolved plan, and on startup it re-enables layout disables recorded before the
  fix with that error (`reenabled_layouts`). Backup `controller.py.before-planfix`. Both controllers restarted (fingerprints = disk);
  r1 kept training (step 49, v5p-64 borrowed from r2 at 22:32 under the priority rule). v6e-64 is still unvalidated.
- 2026-10-20 ~03:45 UTC: borrowing made symmetric (`kloff_priority.may_borrow`; backup `../kloff_priority.py.before-symmetric`). While one run
  is placed, the other may take any of its idle shared slices, so a borrowed slice no longer sits unused under the borrower's assignment.
  At the change the v5p-32, a v6e-32 and the v6e-64 were READY and idle while r2 waited. The leader still gets a slice back at the
  borrower's next committed checkpoint if it needs one. r2's allowed layouts now match r1's: v5p-64 > v5p-32 > v6e-32 > v6e-64, with v6e-64
  unvalidated (plan backup `plan.json.before-alllayouts`). Both controllers restarted (fingerprints = disk). r1 kept training (step 90,
  v5p-64); r2 launched on the v5p-32 from checkpoint 5.
- 2026-10-20 ~07:00 UTC (user: "Allow the 32-way split"). r2's 05:20 v6e-64 attempt failed at startup: the kernel contract
  (`gemma_production_kernel_contract.validate_effective`) allowed rollout EP 4/8/16 only, and the v6e-64 needs EP32. Changes, identical in
  r1 and r2 (backups `*.before-ep32`):
  - the contract allows EP32; the physical mesh check (attn_dp_expert = EP/4, expert 4, model 2) and all other checks are unchanged;
  - `layouts.kv_capacity_ok` derives attention groups from the chip count (EP/4: v6e-32 4, v6e-64 8). It used a fixed 4, which would
    have under-provisioned the v6e-64's KV cache;
  - v6e-64 `kv_blocks` 1024 -> 2048, the same per-chip cache as the v6e-32;
  - the controller lifts layout disables recorded before the change with 'Unvalidated requested inference mesh' (r2's v6e-64 re-enabled).
  EP32 rollouts are unvalidated: the run's existing rollout/actor log-prob consistency checks are the only validation, and v6e-64
  stays in `unvalidated_layouts`. Both controllers restarted (fingerprints = disk); r1 kept training (step 115, v5p-32).
- 2026-10-20 ~09:20 UTC (user: "Make it the preferred slice for the second copy"): r2's plan gains `capacity_policy.preferred='v6e-64'`
  and its layout order becomes v6e-64 > v5p-64 > v5p-32 > v6e-32 (backup `plan.json.before-preferred`). Controller logic is shared with
  r1 and only active when a plan names a preference (backup `controller.py.before-preferred`):
  - while training on another TPU type, `preferred_target` looks for a READY, usable v6e-64; if found, the run writes
    `wants={accelerator,node,at}` to its state;
  - the sampling helper yields a slice of that type when a KL-off run wants it (helper `controller.py.before-preferred`);
  - at the next committed checkpoint, once every v6e-64 host is idle, the run releases its slice (`MOVING_TO_PREFERRED`,
    stops confirmed) and for up to 15 min launches only on that v6e-64;
  - a v6e-64 failure before its first step disables the layout as usual; the preference then lapses and the run returns to the v5p-64,
    which stays assigned and reserved to it.
  The helper's claim never blocks a KL-off launch (`LENDEES`). Tests 17/17 and 18/18 (r1 has no preference, behavior unchanged).
  Restarted r1, r2 and the helper (code = disk). r1 step 134 (v5p-32), r2 step 23 (v5p-64); the v6e-64 is still provisioning.
- 2026-10-20 ~10:50 UTC (user: "free up v5p-64 to run Gemma 4 SFT" / "stop this run"): r2 PAUSED. Reached step 41; resumes from committed
  checkpoint 40 (one step lost). Unit stopped+disabled, all 8 worker units stopped, no processes or VFIO users left, claim closed (LOST).
  The v5p-64 moved to `gemma4-26b-a4b-posttraining98k-sft-20261020` (board + central reservation, unit `gemma4-pt98k-sft-supervisor.service`).
  Previous state backup `controller-state.before-pause-for-sft-20261020.json`. To resume: give r2 a compatible slice, then re-enable its unit.
