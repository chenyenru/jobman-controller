# Step-zero update capture

The v6e-8 smoke entry captures prepared training examples under `<JOB>.worker-0.audit/update-inputs/` before enqueueing them for the actor. Each chunk has an atomic JSON manifest and a checksummed NPZ payload (no pickle). Tokens, prompt/completion masks, advantages, reference/old-policy log probabilities, optional packing metadata and sampler correction weights are preserved, including absent values and dtypes. Text/rewards remain in the existing audit JSONL files.

The current synchronous one-iteration recipe prepares all 32 microbatches before actor consumption. The capture hook saves each preparation chunk, so partial captures are also available after a preparation failure. Full-update replay refuses anything other than 32 microbatches.

After initializing the same step-zero checkpoint, resolved configuration, and trainer code, diagnostic tooling can call `gemma_update_capture.replay_update(engine, capture_directory, current_audit_directory)`. It validates the current context against the saved manifests, requires zero optimizer/iteration counters and an empty accumulator, and executes the actor updates. This is an API for a diagnostic runner, not a replacement production launch command. It does not skip model loading or uncached compilation, does not run generation/reference scoring, and cannot establish end-to-end smoke success. The original smoke remains required for vLLM synchronization and inference parity.

Only local worker files are written; no GCS writes or listings. Data survives process exit but not loss of the worker. Capture cannot recover inputs from an already-exited process that ran without this hook.

Validation: 3 focused tests passed (roundtrip/completeness/config/checksum validation, BF16 preservation, producer-before-consumer capture). Updated entry/staging files compile. Prepared locally, not deployed or TPU-tested; the existing launch payload hash gate must be refreshed through validation before the next launch.
