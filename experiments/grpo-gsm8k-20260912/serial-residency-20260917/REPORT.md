# Serial actor/inference residency retry

Implemented for the single-host v6e8 staged smoke only; unrelated v6e32 work is preserved.

- The learner checks physical device-set intersection, not mesh equality. Colocated actor/inference run with learner async rollout disabled.
- The producer signals completion after its preparation function exits. Actor training waits for that event, avoiding release of buffers still used by preparation. This recipe has 32 microbatches, one iteration, and a queue with capacity 33, so buffering the complete update plus sentinel cannot deadlock the consumer barrier.
- Before the first backward microbatch: block pending work, clear vLLM prefix/KV cache, copy inference state to pinned host, update both runner.state and runner.model, refresh state_leaves, delete old inference device arrays while protecting actor aliases.
- Incidental rollout syncs during actor load/offload are suppressed across all microbatches. Inference during the training phase raises an error.
- At the learner's normal post-update sync: restore original inference shardings; execute normal weight synchronization and KV reinitialization. Memory statistics and phase changes go to residency.jsonl and the combined worker log.

Validation: 3 targeted residency tests and 32 staged/cache/parity/layout tests passed. Live TPU runner load/cache methods were read and match the ownership assumptions. Tests use CPU arrays and do not prove TPU memory fit. Host optimizer and numerical trainer code are unchanged, preserving compatibility with the previous verified 16-microbatch cache.

Authorized retry: gemma4-base-grpo-v6e8-staged-west4-20260917-r4, same Europe TPU and exclusive claim. The bounded launcher rechecks previous failure, ownership and all-device idleness before dispatch; it will not duplicate an existing dispatch. Training configuration/token budget unchanged. Additional host RAM for inference state is checked before offloading. Production is not authorized by this diagnostic.

Verified launch status: controller dispatched r4 at 2026-09-17 01:08:25 UTC and exited successfully. Independent worker observation at approximately 01:09:23 UTC confirms wrapper/child processes 75253/75254, resolved configuration passed, eight TPU devices detected, and checkpoint restoration started. No completed backward or optimizer step is verified, and the new W&B URL has not yet appeared.
