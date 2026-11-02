**A and F remain incomplete. B–E and G resolve their stated changes, with a remaining nested-coordination gap noted below.** No confirmed blocker on the normal fresh-start path.

| Fix | Verdict | Evidence |
|---|---|---|
| A | **Not resolved** | [launch_train.py:21](/home/rebecca/geo3k-8b-v5p64-20261009/launch_train.py:21): pattern avoids self-matching, but exit-status parsing is unsafe. Claim-file writes are guarded; the heartbeat at line 53 remains outside the handler. No supervisor performs final release. |
| B | **Resolved** | [train_entry.py:154](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:154): only rank 0 looks up the summary; all ranks receive the same status and coordinate preparation failures. |
| C | **Resolved** | [launch_worker_train.sh:42](/home/rebecca/geo3k-8b-v5p64-20261009/launch_worker_train.sh:42): fresh and resumed attempts receive attempt-specific W&B IDs. |
| D | **Resolved** | [train_entry.py:130](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:130): existing summaries validate manifest/step and replay; new summaries are published after logging. The staged `k+1` row merges correctly with training’s `k+1` commit. |
| E | **Resolved for entry-layer exchanges** | [train_entry.py:62](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:62): exchanges use coordination-service KV, with no TPU collective calls remaining in this file. Nested generation failures still have a gap below. |
| F | **Not resolved fully** | [tracking.py:192](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/tracking.py:192) correctly returns Orbax’s outcome after waiting; all hosts must report success. However, [train_entry.py:113](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:113) also rejects recovery beneath **unfinished** checkpoints. |
| G | **Resolved** | [protocol-train.json:130](/home/rebecca/geo3k-8b-v5p64-20261009/protocol-train.json:130): the obsolete evaluation-only recovery note is removed. |

**Confirmed findings, ranked**

1. **Major — interrupted GCS saves block usable-checkpoint recovery.**  
   [train_entry.py:113](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:113) treats every higher numeric directory as a checkpoint. Orbax 0.12.7 writes GCS saves directly into the final numeric directory and creates a completion marker afterward. A crash while writing `160/` therefore makes restoring valid step 80 fail indefinitely.  
   **Fix:** distinguish committed checkpoints from unfinished saves using Orbax’s finalization metadata/API; reconcile unfinished destinations before retrying. Valid newer checkpoints should still receive explicit handling.

2. **Major — failed probes can falsely establish absence.**  
   [launch_train.py:22](/home/rebecca/geo3k-8b-v5p64-20261009/launch_train.py:22) tests `'rc=1' in stdout`. If `pgrep` is unavailable, the shell prints `rc=127` and exits successfully; eight such responses produce `ABSENT`. Reproduced with isolated mocks.  
   **Fix:** parse an exact status value and accept only `1`; classify every probe error as `UNKNOWN`. `ABSENT` and `UNKNOWN` themselves are valid `ex.observe()` inputs.

3. **Major, carried forward — claims still prevent recovery after failed launches.**  
   [launch_train.py:34](/home/rebecca/geo3k-8b-v5p64-20261009/launch_train.py:34) rejects `UNKNOWN`, while [external.py:164](/home/rebecca/repo/jobman/jobman/external.py:164) requires the second qualified absence observation before releasing it. The missing supervisor leaves this unresolved. The post-claim heartbeat at launcher line 53 also remains unguarded.  
   **Fix:** implement supported reconciliation/recovery, verify termination across workers, and cover the remaining post-claim operation.

4. **Major — image preprocessing can put hosts on different barriers.**  
   At [runtime.py:688](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runtime.py:688), one host’s `measure_vision_shape()` exception bypasses the internal shape gather. It enters `eval_generate…` through [train_entry.py:181](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:181), while peers wait at `rollout_vision_shapes…`. This causes mismatched waits until timeout; it is **not** `_seq` drift.  
   **Fix:** coordinate shape-preparation errors inside `generate_in_chunks()` before its shape gather.

**Additional checks**

- **Counter/key ordering:** no mismatch found in normal evaluation, unscheduled/already-done returns, coordinated exceptions, restore, or save paths. Unique labels plus `_seq` prevent entry-layer key reuse. Internal rollout keys distinguish negative evaluation steps from positive training steps. This assumes whole-attempt restarts with a fresh coordinator.
- **Configuration:** [runner.py:238](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runner.py:238) sets `_CONFIG` before restore/evaluate/save hooks. `runtime.run_id` comes from the common YAML; launch overrides affect only W&B IDs and resume settings.
- **W&B:** jumping a fresh run from history step 0 to `k+1` is valid. `commit=False` leaves that row open; training commits it, or normal `finish()` flushes the final evaluation. `define_metric` correctly supplies the held-out optimizer-step axis.
- **Orbax:** cached 0.12.7 returns `False` for skipped saves and `True` for initiated saves; waiting checks asynchronous completion. `force=True` bypasses scheduling but does not overwrite existing checkpoints. Here step 240 is on cadence, so `force=False` is correct. `epath` preserves `gs://` and supports listing.

**Suspected — major timeout/operation-hang risk**

The [KV timeout](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runtime.py:886) defaults to **30 minutes of waiting**, not a deadline enclosing generation/save/restore. Cached Orbax separately defaults to **20 minutes** for asynchronous saves. The recorded storage test uses a small array, so it does not establish adequacy for 79 GB. Slow saves may time out earlier; an operation that never returns never reaches the outer exchange. Configure operation deadlines/watchdog recovery and size them from representative timings.

Review stayed local and read-only. Syntax, recorded hashes, and isolated control-flow/probe/W&B checks passed; no training, network, GCS, TPU, SSH, or credential-file access occurred.