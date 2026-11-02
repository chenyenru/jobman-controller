# Follow-up 2: per-microbatch optimizer round trips (live evidence, A e6b46d4cfb20, 15:10 UTC)

The offload works on the TPU: accumulation fits (no OOM; microbatches 1457..1460 of step 46 advanced), each move frees
6.33 GB (device_bytes 12.66G -> 6.33G). But tunix calls update_actor once per MICROBATCH, so the entry's post-call
`ensure_optimizer_on_device` (Fable review #3) moved the optimizer back after every microbatch (GRPO_OPTIMIZER_OFFLOAD
3.4 s + GRPO_OPTIMIZER_OFFLOAD_RECOVERED 5.5 s per ~12.4 s microbatch: ~4.8 min per step).
Change (followup2-step-end-recovery.diff): drop the per-call recovery; ensure_optimizer_on_device runs at the start of
RLEngine.sync_weights (end of each global step, wrapped after gemma_serial_residency's wrapper so it runs first).
Between microbatch calls the optimizer stays on pinned host; the only reads there are int(optimizer.step[...]) in the
entry's measured wrapper and gemma_intermediate_cache.py:79/136: `Variable[...]` returns the same array object and
int()/np.asarray do a host read; a CPU check with a compile spy recorded no XLA compilation for these reads.
Questions: anything between microbatch calls (tunix rl_learner/grpo_learner loop, serial residency prepared/train
hooks, intermediate cache, metrics) that computes on the optimizer or needs it on device? Is sync_weights reliably
called at the end of every global step before checkpoint/rollout? Blocking?
