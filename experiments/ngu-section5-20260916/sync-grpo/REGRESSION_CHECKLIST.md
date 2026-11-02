# Synchronous GRPO smoke gates
- [x] Pinned base weights and dataset; no Thinking replacement.
- [x] Exact prompt/EOS/new-token budget retained; all prompts validated.
- [x] Request seed unsupported: engine seed1, request seedNone.
- [x] Isolated reference scorer ANTLR4.11; inference runtime unchanged.
- [x] RLConfig schema required for native model configuration; CPU validation passed.
- [x] Batch128=8x16, microbatch1x128; batch data/FSDP axes1, tensor axis8; reference/actor scoring microbatch1.
- [x] Objective unit tests cover mean-only advantages, asymmetric clip, TIS, token mask, accumulation denominator.
- [x] Exact TPU model restore, flash attention forward/backward and memory fit.
- [x] Actor/rollout logprob agreement inspected; KL=0 requires no separate reference model.
- [x] Finite nonzero update, saved FP32 optimizer/master state, restore and updated-generation roundtrip.
- [x] Disk capacity for retained recovery checkpoints, production restart and atomic checkpoint commit.
- [x] Production approval record after all smoke gates pass: checkpoint 2, protocol d04e14dee8462e5af2af088ba318d1a1bbde861cdc572b05cc26ec4121ecceef.

- Optimizer initialization and updates require explicit parameter-matching shardings; otherwise Adam replicated buffers exceed HBM.
- Flax NNX mutable nonparameter state must be passed explicitly through JIT and reconstructed inside the nested grad trace. CPU reproducer confirms TraceContextError without reconstruction and correct gradient with it.
- Orbax StandardCheckpointer is asynchronous in runtime 0.12.4: retain its context and explicitly wait_until_finished before recording a committed step; verify final metadata and restore. Never count a temp checkpoint as saved progress.

- Grouped backend n=16 produces first-token probability outliers during continued decoding (max 12.184 in initial batch; 3.875 in 64-token reproducer). Use sixteen independent n=1 requests; preserve logical K=16. Corrected full-budget 128-completion/160269-token validation: MAE 0.01356, p99 abs delta 0.14655, maximum first-token delta 0.28986.
- Original full-state checkpoint restore verified Adam count=1, all finite, BF16 export equals rounded FP32 master. It is diagnostic-only because its grouped sampler failed validation.
- Regional checkpoint storage approved and checkpoint 1 upload/download/full-state restore verified. Additional raw-response/probability uploads were rejected by automatic approval review; future backups exclude those payloads and retain them in verified local compressed archives. Specific response-upload question remains pending.

- Separate n=1 requests alone did not prevent later first-token outliers (max 5.92749). Prefix caching is now explicitly disabled. Replacement 128-response/83582-token batch passed: mean abs delta 0.0129281, maximum first-token delta 0.259166. Suspect batch is preserved and was never applied as an optimizer update.
- Before every optimizer update, enforce mean absolute logprob delta <0.2 and maximum first-token delta <2. Preserve same token budget and sampling parameters.
- Interrupted regional downloads retain a restore-in-progress marker until every pinned object passes size/checksum verification. Targeted partial-download recovery tests passed.
- Checkpoint-only backups retain numeric dataset cursor/revision/seed, optimizer and model states, aggregate metrics and code/protocol; generated responses and token probabilities remain local.

- [x] Recovery-request handoff rejects changed claim/boot, non-step12 requests, newer local progress and conflicting existing receipts; idempotent same request. Nine focused local tests passed. No live recovery dispatched.

- Recovery approval revision: handoff and smoke require exact step19; step12 rejected; newer committed/durable progress still blocks rollback. No TPU smoke claimed.
