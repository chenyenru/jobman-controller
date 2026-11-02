# Review: KL-off RL-Zero controllers, v6e-64 EP32 layout, base T=1 sampling helper (2026-10-20)

Reviewer: Claude (Fable 5.1), read-only. Scope: the 12 files listed in README.md plus the current sources under
`grpo-gsm8k-20260912/{rlzero-beta0-fp32-20261016,rlzero-beta0-fp32-r2-20261019}` (byte-identical controller/layouts/entry/contract),
`grpo-gsm8k-20260912/kloff_priority.py`, `grpo-gsm8k-20260912/regional_plan.py`, `base_sampling_coord.py`, both sampling controllers,
`jobman/external.py` (claim semantics), the controllers' state files and logs, and the archived worker logs of the failed v6e-64 /
v5p-32 attempts. Nothing was modified, restarted or launched; GCS access was limited to region-local metadata reads of four objects.

Line numbers refer to the current files on disk (`controller.py` = rlzero-beta0-fp32-20261016/controller.py, identical in r2).

---

## Findings, ranked

### HIGH-1  A failed or handed-over attempt leaves its own Jobman claim in UNKNOWN; the run is then silently blocked from every slice

**Where.** `controller.py:343-345` (failure path) and `controller.py:308-310` (new hand-over path) call `STORE.observe(..., 'ABSENT')`
exactly once and then `STATE.pop('attempt')`. In Jobman (`jobman/external.py:162-166`) a single ABSENT only moves the row to
`UNKNOWN`; `LOST` requires a second ABSENT >= 30 s later (and the claim to be >= 10 min old). `UNKNOWN` is in `ACTIVE`, so
`placement_conflict()` (`controller.py:29-33`, "one placement per run") returns True for every other candidate and `launch()`
returns at line 128/143 **without any status/reason**. The only code that performs the second observation is a `launch()` on the
*same* resource id (line 126-127) by a KL-off controller; the helper never fences board-held slots (helper `controller.py:478`);
`cloud_preemption_adapter.py` fences only after a positively observed cloud preemption.

**Observed, not hypothetical.** r2's v6e-64 attempt a4989c0c failed at 06:10:29 (kernel-contract EP32 rejection), which also
*disabled* the v6e-64 layout (`controller.py:336-338`), so r2 could never launch on that slice again and therefore could never
fence its own row. r2's log lines 3938-3959 show 18 minutes of `PENDING_CAPACITY ... compatible_ready: 2` with no launch and no
reason. The row became LOST only at 06:28:56 when the v6e-64 was preempted (row `absent_since 06:10:29`, `observed_at 06:28:56`);
r2 launched on the v5p-64 in the very next loop (06:29). Had the v6e-64 stayed READY, r2 would have been stuck indefinitely.

**Hand-over variant.** After a hand-over the yielding run's claim stays UNKNOWN until the *leader* launches on that very slice.
If the leader launches elsewhere first (it takes the first candidate in `capacity_policy.accelerators` order), has that layout
disabled, or is blocked by `retry_permitted`, the yielding run cannot resume anywhere and nobody reports why.

**Fix.** (a) After stopping the units, keep re-observing ABSENT on every loop until the row is `LOST`, exactly as the NOT_FOUND and
PREEMPTED branches already do (`controller.py:275-282`), e.g. keep a `fencing` list in STATE; (b) make the `placement_conflict`
early-returns emit `status('PENDING_CAPACITY', reason='own claim <run> still ACTIVE on <rid>')`; (c) optionally let
`placement_conflict` ignore the controller's own rows whose `absent_since` is set once the node has been verified idle.
Note also the 10-minute floor in `external.py:164`: a claim that fails within 10 min of creation cannot become LOST at all until then.

### HIGH-2  Wait/hand-over use the leader's *plan* accelerators, not what the leader can actually launch -> idle-capacity deadlock

**Where.** `kloff_priority.py:70-78` (`should_wait`, `should_hand_over`) check `accelerator in _accelerators(lead)` (plan.json).
The leader's `disabled_layouts`, `retry_permitted`, and node health are not consulted; `controller.py:123` and `:301` act on it.

**Scenario.** r1 (leader) has v6e-64 disabled (it did, from 2026-10-19 until 07:12 today). r1 is preempted and waits. r2 is running
on the v6e-64: `should_hand_over` is True -> r2 stops at its next committed checkpoint (or immediately if no new step). r1 never
launches on the v6e-64 (filtered out at `controller.py:353`). r2 will not relaunch there (`should_wait` True). The helper will not
use it either (both KL-off runs must have an attempt, helper `controller.py:163`). The 64-chip slice idles until r1 finds other
capacity, and HIGH-1 keeps r2 blocked everywhere meanwhile.

**Fix.** In `kloff_priority._accelerators(lead)` subtract `state['disabled_layouts']` of the leader (the module already reads the
sibling's state); only hand over when the specific node is READY/HEALTHY and the leader has been waiting for at least N consecutive
observations; let the leader record in its state which resource it is about to take so the follower yields only that one.

### MEDIUM-3  The leader looks "waiting" while it is staging its own launch -> needless hand-overs / killed restores

**Where.** `kloff_priority.py:52-54`: `waiting = live and not attempt`. `controller.py:151` sets `attempt` only after `stage()` (tar to
every host, verification, second idle proof, registry write, claim), i.e. minutes after the controller decided to launch.

**Scenario.** r1 is preempted, finds a free v6e-32 and starts staging. r2 is on the v5p-64 in its 60-minute restore/compile with
`step <= start_step` (true for the current attempt ade75cb9). `should_hand_over` is True and the "immediate" branch fires: r2 kills
its attempt and yields the v5p-64. r1 lands on the v6e-32 anyway; r2 then relaunches on the v5p-64 from zero. Cost: ~1 h of 32 chips
per occurrence, and the r1/r2 pair now sits on the worse assignment.

**Fix.** Treat phases `STAGING_DEPLOYMENT`/`STAGING_RUNTIME` (and any status younger than ~2 loops after `PENDING_RECOVERY`) as not
waiting, or require `waiting` to hold for >= 2 consecutive hand-over checks (90 s) plus the leader's `compatible_ready == 0`
excluding the follower's slice.

### MEDIUM-4  Hand-over treats a *committed* checkpoint as a *restorable* one; r2 has lost all progress since step 5

**Where.** `controller.py:222-232 checkpoint_committed` reads only `_CHECKPOINT_METADATA` (`commit_timestamp_nsecs` + item handlers);
`regional_plan.region_local_step` additionally requires `commit_success.txt`. Neither establishes restorability (AGENTS.md: usable,
uploaded and restore-verified are distinct).

**Evidence.** r2's `actor/5` has committed metadata (`commit_timestamp_nsecs=1792384834...`) and `commit_success.txt`, yet the v5p-32
attempt 8b0a95d01b83 failed with
`orbax ... NoEntryError: "Failed to load checkpointable: model_params due to incompatible handler PyTreeHandler ..."`
(`failures/8b0a95d01b83/worker-3.log:3277`, wrapped as `ValueError: Failed to restore from step 5` at :3312). r1 restored
v6e-32- and v5p-64-written checkpoints on the same v5p-32 host before and after, so the runtime is not the obvious cause; I could not
determine the root cause (unsure). r2 has made no optimizer step since step 5 (~27 h, 5 attempts: preemption, restore failure,
preemption, EP32 contract rejection, and the current v5p-64 attempt at ~60 min of INITIALIZING, within the ~58 min r1 needed on the
same TPU type). If ade75cb9 also fails on step 5, the checkpoint must be declared unusable and r2 restarted from the base
checkpoint (authorized by AGENTS.md; report 5 lost steps).

**Fix.** Check `commit_success.txt` too; prefer to hand over only at a step whose checkpoint has already been restore-verified
(record `restore_verified` steps when an attempt resumes from them and progresses), otherwise keep training. A hand-over at an
unrestorable checkpoint would lose everything since the last verified one.

### MEDIUM-5  EP32 / v6e-64 layout: mesh is right, KV math is self-consistent, but memory headroom is unproven and the group formula is heuristic

What checks out (from the archived 2026-10-20 05:22 v6e-64 attempt, `failures/a4989c0c40af/worker-0.log`):
- `tpu_runner.py:879 Init mesh ... attn_dp_expert: 8, expert: 4, model: 2` (log line 2080) equals the contract's expected mesh for
  ep=32 (`gemma_production_kernel_contract.py:48`); `rollout_expert_parallelism=devices//2=32`, TP 2, DP 1 as the entry asserts.
- The KV cache is sharded on the block axis over `('data','attn_dp','attn_dp_expert')` and on heads over `('model','expert')`
  (log line 2219). So per-group blocks = total/8, and 2048 blocks on v6e-64 give the same 256 blocks per group and the same per-chip
  cache as 1024 blocks on the proven v6e-32. `kv_capacity_ok` (layouts.py:78-80): 2048*128 = 262,144 >= 8*4*4352 = 139,264.
  With the earlier 1024 blocks the runtime check at `gemma_production_entry_20260919.py:194` would have failed; the 2048 change is needed.

Concerns (unsure, bounded by the unvalidated-layout disable at `controller.py:336-338`):
- vLLM computed `num_gpu_blocks=1827` at `hbm_utilization_vllm=0.6` and the override will now force 2048 (12% over its own estimate);
  the vLLM arena coexists with ~6.5 GiB/chip fp32 master weights plus activations on 31.25 GiB chips. Whether the proven v6e-32 run
  had the same overcommit ratio is not recorded here. First EP32 attempt: capture the `Overriding num_gpu_blocks=` line and HBM after
  `Init kv-cache`, and the first `train_step` peak.
- `groups = devices//8 if long_context_cache else 1` is a heuristic, not derived from the allocator: v5p-64 also runs
  `attn_dp_expert=4` but is counted as 1 group (and with 256-token blocks the formula under-counts its real capacity). It is
  validated only by the v6e-32 run; the runtime check uses the same formula, so it cannot catch a wrong assumption.
- Documentation mismatch: `layouts.py:26` says "128 experts -> 4 per chip" while the contract reports `kernel_expert_shards = ep*2 = 64`
  (2 per shard). One of the two is wrong; harmless at runtime, but the provenance record should be right.
- Training mesh FSDP16 x CP2 x TP2 on the 8x8 v6e-64 torus requires split physical axes (as FSDP8 x CP2 x TP2 did on the 4x8 v6e-32,
  which worked); not checkable statically.
- Gradient accumulation 16 (micro 2) vs 4/8/32 on the other layouts: effective batch is unchanged, but if the GRPO loss is averaged
  per micro-batch before accumulation, token weighting differs slightly between layouts. Pre-existing property of the multi-layout
  design, not introduced here; worth one line in the plan's "unchanged" statement.

### MEDIUM-6  Helper lending rule: fail-closed, but thrashes and starves lent capacity

**Where.** helper `controller.py:157-163 yield_slot` requires *both* KL-off controllers to be live with an attempt elsewhere;
`:376-382` stops every part the moment that is false. Each stop discards 16 in-flight questions and each relaunch reloads the
checkpoint on 16 hosts (~10 min). KL-off attempts end often (r2: 5 attempts in 24 h), and after a KL-off failure the helper stays
off the slice even when neither KL-off run can use it (e.g. disabled layout, HIGH-1/HIGH-2 states). Not a correctness bug; it is
the conservative side of the user's "stop as soon as either needs one" rule.

**Fix (optional).** Yield only when a *waiting* KL-off run's enabled layouts include this TPU type and the node is READY for it;
keep the current rule as the fallback when the sibling state is unreadable.

### LOW-7  Hand-over pops the attempt without confirming the workers stopped

`controller.py:304-310`: `stop_unit` return codes are ignored and `observe_absence` runs immediately. An SSH timeout raises and the
loop retries (safe), but a non-zero exit (e.g. `sudo -n` refusal) is swallowed; the claim is marked ABSENT while training may continue
and keep writing checkpoints to r2's root, which r2 later also resumes elsewhere (two writers). The leader's all-host idle proof
prevents a double placement; the two-writer case needs the stop to fail silently. Fix: re-run `observe(a)` and require
`all(not w['active'])` before observing ABSENT, else retry next loop.

### LOW-8  Priority inversion is not handled (design gap)

Right now the leader r1 (step 116) runs on the v5p-32 while the follower r2 (step 5) occupies the v5p-64, because r2 took the v5p-64
when it came back while r1 already had an attempt. The rules act only while the leader is *waiting*; there is no mechanism to move the
leader to the better slice. Fine if intended; mention it to the user since the user's stated goal is "the first run has more
progress".

### LOW-9  Board-assignment drift and two views of ownership

`controller.py:141-142` moves `assigned_resource_ids` to the borrower on every borrow, so registry ownership follows whoever last
launched (today v6e-64 and v5p-64 are under r2, the v6e-32s and v5p-32 under r1). `reserved_elsewhere` reads both the board snapshot
and the registry, so launches stay correct, but the snapshot currently shows `us-east5-b-v6e64-one-20261012:0` with
`assigned_experiment_id: null, reservation NONE` while the registry lists r2 (unsure why; possibly no current observation for the
replaced TPU). Anything that trusts the snapshot alone could treat it as free.

### LOW-10  Sampling coordination: small double-work window; helper jobs are half-size

`base_sampling_coord.py:25-44` reads the other site's `state.json` without locking; `pending()` in both controllers is evaluated
every 15 s. When the two fronts meet, both sites can lease the same position inside one loop and both will sample it (same protocol,
different manifest hashes). Dedupe by position when merging; results are per-site local `.ref.json` files so the merge needs no
cross-region read for accuracy metrics (per-token `.npz` stay split across regions). Also helper `controller.py:436-438` extends a job
upward (`t.start+1`), which for a top-down worker is already done, so v6e-8 helper jobs are always 1 question (decode batch 8 still
fully used by the 8 samples; harmless).

### LOW-11  Fail-open/fail-closed inventory

Fail-closed (good): `reserved_elsewhere` on any error (`controller.py:103-104, 111-112`); `checkpoint_committed` returns False on
error (keeps training); helper `training_live` read errors -> yield; Europe `yield_slot` with `YIELD_TO={}` -> board-held slots are
never taken; helper never fences shared slots. Fail-open (acceptable, protected by idle proof + claims): `kloff_priority._state`
exceptions -> sibling treated as not live -> nobody waits; `COORD._leased` exceptions -> empty set -> possible double lease.
Liveness thresholds differ (900 s in kloff_priority, 600 s in the helper); a KL-off controller stalled 600-900 s is "live" to its
sibling but "dead" to the helper.

### LOW-12  Small inaccuracies

- `failure_diagnosis` (`controller.py:214-221`) matches `Failed to import from vllm._C` WARNING lines; the EP32/PLANFIX re-enable logic
  (`:261-264`) greps that text, and the re-enable `reason` string says "stale capacity_policy bug" even for the EP32 case (r2's record).
- Budget re-run (`06`, `budget-rerun .../controller.py:117-124`) yields only to r1, not r2; practically moot (every v5p-64 is
  assigned/reserved) but inconsistent with the sibling rule.
- Stale text: r2 `plan.json capacity_policy.note` "v5p-64 only"; controller docstring and entry docstring omit v6e-64;
  `GEMMA_V6E{devices}_RESOLVED_CONFIG_PASSED` prints `V6E16` on the v5p-32.
- `total_steps` is `PLAN['total_steps']` in the controller but hard-coded 233 in the entry (uploader, progress record, W&B hp, budget).

---

## Observations on the live state (for the user, not code defects)

- r1: step 116 on the v5p-32 (its own slice), healthy, checkpoint 115 committed; both controllers restarted at 07:36:59 on the
  current code (`controller-identity.json` pids 434022/434023).
- r2: no measured progress since step 5 (2026-10-19 ~04:40 UTC). Current attempt ade75cb9 on the v5p-64 is ~60 min into
  INITIALIZING (all 8 workers active, "Compiled train_step cache size: 0"); r1 needed ~58 min to its first step on the same TPU type,
  so not yet anomalous. If it fails to restore step 5 again, see MEDIUM-4.
- Helper: 46/1,119 done top-down (v6e-32, v6e-64 and v6e-8 layouts all validated); Europe: 456/1,119 bottom-up. All us-east5-b
  v6e slices are currently CREATING (preempted), so the helper is idle for capacity reasons, not policy.
- The controller VM is in us-east5-a, so `checkpoint_committed`'s direct GCS metadata read is region-local (no cross-region read).

---

## Checked and found correct

- EP32 contract (`01`): the widened `ep in (4,8,16,32)` keeps TP 2 / DP 1 and the physical-mesh equality check; the expected mesh for
  ep=32 matches the mesh vLLM actually built on the v6e-64 (log evidence above). `attention_batch_shards=8` matches the KV block-axis
  sharding.
- Layout (`02`): `LAYOUTS` now follows `capacity_policy.accelerators`; v6e-64 = 16 hosts x 4 chips, FSDP16 x CP2 x TP2 = 64 devices,
  micro 2 (`32 % 2 == 0`, `(2*8) % 16 == 0`), accumulation 16 -> effective batch 32 x 8 unchanged; `kv_capacity_ok` holds for all four
  layouts (`test_layouts.py` covers each through the entry's `validate_config`).
- Entry (`04`): `validate_config` pins batch 32, 8 generations, 1 iteration, `num_batches=234`, `learning_rate_schedule_steps=233`,
  fp32 `weight/mu/grad_dtype` with bf16 compute, T=0.9/top-k 50/top-p 0.95, reward weights, `rollout_expert_parallelism=devices//2`,
  bucket/region prefixes, attention tiles, and now `rl.grpo_beta == 0.0`; `main()` asserts `process_count == workers` and
  `device_count == devices`; vLLM engine dtype forced to bf16; stop token ids unchanged.
- Controller (`03`): `nworkers`/`parallel`/`trust`/`ssh`/`idle`/`stage`/`observe` consistently sized by the layout; candidates require
  `len(networkEndpoints) == workers` and zone match; sort order follows the plan. The 2026-10-20 fix
  (`resolved = dict(resolved, capacity_policy=PLAN[...], layouts=...)`) is correct: `regional_plan.resolve` deep-copies the *previous*
  attempt's plan, so the worker's `layouts.py` otherwise saw a stale `accelerators` list (that is exactly the 50ed101d
  `Unsupported production placement: v6e-64` failure, and the PLANFIX re-enable matched that diagnosis).
- Borrowing: registry edit happens under `request_lock`, after a fresh `placement_conflict` check, validated by `BoardRegistry` and
  written atomically; only `kloff_priority.RUNS` members can be borrowed from (`test_preflight.py` asserts this); claims remain one
  whole-TPU owner per resource (`external.py` unique index). Hand-over is restricted to `step % checkpoint_period == 0` with committed
  metadata or to attempts with no new step, so no *completed and committed* step is discarded.
- `regional_plan.py`: unchanged; us-east5-a/-b both resolve to `rebecca_east5`; no cross-region path appears; HF relay disabled.
- Sampling (`07-10`): `manifest/subset.json` byte-identical across sites (sha 02833a3b...), `behavior_sampling.py` identical,
  worker differs only in name/region/bucket (helper preflight normalizes and asserts), sampling key
  `fold_in(fold_in(PRNGKey(seed), 100000+index), t)` is topology-independent; refs are validated against lease, bucket, region and
  subset indices; completion is the union of both sites; Europe keeps shards in `rebecca_europe_west4`, helper in `rebecca_east5`.
- Helper placements: v6e-64 (16 single-host parts, validated), v6e-32 (8 single-host parts, canary first, now validated),
  v6e-8 (ep4 x tp2, batch 8); `MAX_PLACEMENTS` one per type; shared claim per split slice is released only by the last part.
- Budget re-run (`06`): yields while r1 waits, never borrows KL-off slices (no `KP` import), currently correctly blocked by r2's central
  reservation of the v5p-64.
