One confirmed launch blocker, plus evaluation and recovery bugs. Review used local reads and static checks only; no files changed or credentials opened.

Confirmed findings, ranked:

1. **Blocker — rollout batch 16 exceeds vision caps.** [config-train.yaml:46](/home/rebecca/geo3k-8b-v5p64-20261009/config-train.yaml:46)  
   Each chunk contains 16 images, including repeated generations. [measure_vision_shape():136](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/rollout/qwen3vl_vanilla_rollout.py:136) computes `windows=sum(grid[:,0])+1`, therefore at least **17**, against `forced_windows=8`. [runtime.py:402](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runtime.py:402) raises before the first training generation.  
   **Fix:** size all three vision caps for 16 images: windows ≥17; patch/HW caps must also cover their aggregate, potentially 16,384 each at this pixel cap.

2. **Major — training baseline silently reuses the old 2048-token evaluation.** [train_entry.py:102](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:102)  
   The previous baseline’s eight local upload receipts identify these exact GCS object names. Existing objects cause fresh 4096-token outputs to be discarded; aggregation validates only indices, then labels old results with the new manifest and budget. Partial resumed evaluations can likewise mix incompatible results.  
   **Fix:** namespace results by protocol hash and checkpoint/attempt identity; validate every reused shard’s identity before aggregation. Preserve the old baseline.

3. **Major — post-training held-out metrics are dropped by W&B.** [train_entry.py:115](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:115), [tracking.py:514](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/tracking.py:514)  
   Training commits optimizer step 20 before evaluation logs `step=20`; W&B has already advanced to 21. This affects every nonzero scheduled evaluation. Resuming behind previously logged progress also drops replayed training metrics.  
   **Fix:** use monotonic history steps with an explicit optimizer-step axis consistently across training, evaluation, and resumed attempts, or coordinate commits and resume histories explicitly.

4. **Major — resume skips evaluations interrupted after checkpoint saves.** [runner.py:425](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runner.py:425), [runner.py:1292](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runner.py:1292)  
   Checkpoints precede evaluation. A crash after saving 80/160 skips that checkpoint’s evaluation on resume. After saving 240, resume immediately exits, permanently omitting the final evaluation. The wrapper then reports `FAILED` because no fresh progress line sets `step=240`, yet exits zero.  
   **Fix:** reconcile and finish a missing evaluation at the restored boundary before advancing or exiting; handle already-completed training explicitly in the wrapper.

5. **Major — failed launches leave claims that block retries.** [launch_train.py:18](/home/rebecca/geo3k-8b-v5p64-20261009/launch_train.py:18)  
   Claim creation precedes staging/key/SSH checks. Failure afterward leaves `LAUNCHING`; the next invocation rejects it at line 16 despite idle devices. Neither the launcher nor wrapper reconciles that claim.  
   **Fix:** perform fallible preflight before claiming, and integrate supported Jobman observation/reconciliation for failed launches and terminated attempts.

6. **Minor — durable checkpoint status is absent on seven workers.** [train_worker.py:24](/home/rebecca/geo3k-8b-v5p64-20261009/train_worker.py:24), [train_entry.py:75](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:75)  
   Only rank 0 prints the receipt; other wrappers always retain `latest_durable_step=null`. Restart also resets this field until another save.  
   **Fix:** emit the verified durable step on every rank after successful coordination and initialize durable status from validated restore information.

Unconfirmed concerns:

- **Possible major — asymmetric failure handling:** [train_entry.py:61](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:61) leaves underlying save/wait exceptions outside coordination; evaluation uploads and rank-0 aggregation are also unguarded. One rank can exit while peers wait. Evaluation barriers time out; a permanent checkpoint deadlock is **not established**. Add coordinated error handling at safe host boundaries.
- **Possible major — skipped saves accepted as fresh:** [tracking.py:192](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/tracking.py:192) ignores `manager.save()`’s result. Verify deployed Orbax behavior when resuming an older checkpoint with newer checkpoints present; the hook could validate an existing commit instead. Distinguish new saves from validated reuse.

Coverage of the eight requested checks:

1. **Data order:** correct. All 240 minibatch index mappings match contiguous 128-prompt slices. Generation chunking preserves order.
2. **Sampling manifest:** the override correctly makes the epoch limit `60×4=240`. `shuffle_seed:null` correctly prevents optimizer-chunk reshuffling. Some inherited sampling-description fields remain stale.
3. **Checkpoint hook:** normal-path collective participation and rank-0 error broadcast align. `epath` handling and final-save `force` forwarding are correct. Retention is delegated to Orbax before receipt verification; exact deletion/failure timing remains unverified.
4. **Evaluation:** `19×4=76` per rank, seven padding exclusions, and the 4096-token assertion are correct. Findings 2–4 affect results and recovery.
5. **GCS paths:** no remaining active checkpoint/resume collapse found. Explicit local sample paths avoid the still-unsafe GCS-derived default sample directory.
6. **Resume:** flags, typed parsing, full-state counters, and rollout-weight synchronization align. Steps 80/160 skip exactly 1,280/2,560 local prompts.
7. **Wrapper/bash:** regex matches the actual rollout-end loss line, reporting every four updates. Syntax and empty-array expansion pass local checks; status defects are above.
8. **Protocol:** numerical training settings and recorded file hashes match. The top-level `train_order_sha256` still names the old parity order; the nested hash used by training is correct. Storage decision text also remains stale.