# Gemma 4 v6e-8 training / vLLM layout audit — 2026-09-16

## Result

The historical r6 run really used vLLM, with MaxTextForCausalLM and the TPU inference backend. Source: `host-offload-validation/r6-worker-snapshot.log`, model registration and engine initialization at 06:53–06:55 UTC. The pinned `train_rl.py` constructs `MaxTextVllmRollout` explicitly.

However, the eight-device host-optimizer launcher bypassed the strict transfer, routing, ownership and numerical-parity entry used by the 32-device smoke. Its resolved configuration also retained `use_weight_converter=true`; that selects the Gemma HF-oriented converter even though the actual destination is MaxText. Disabling it is an announced implementation correction, not a change to batch, token budget, optimizer or model.

## Corrected local payload

- The v6e-8 host-optimizer branch now enters `gemma_v6e8_train_entry.py`, sharing the guarded smoke implementation with an explicit eight-device profile.
- Require the actual MaxText vLLM rollout/sampler classes, shared actor/rollout physical-device membership, and the exact resolved eight-device topology. Record physical axis order and device order.
- Disable the incompatible converter. Enable strict parameter coverage, explicit KV-head repetition and Gemma MoE padding/fusion, preserving actor aliases. Transfer memory kind before changing mesh/device order.
- Reuse the corrected EP gate/up layout: the EP consumer gathers the full MLP dimension, so it needs global gate/up halves and matching global down-projection padding, even though stored weights have a TP partition.
- Reuse actor-equivalent top-k routing (logit top-k, FP32 softmax) and explicit inference kernel/precision checks.
- Keep vLLM-owned weights device resident; do not send `model() is None` through generic NNX offload/update paths.
- Require raw sampled-token actor/vLLM log-probability parity before training and after exactly one measured optimizer update and learner weight sync. Diagnostic raw logps are removed before GRPO consumes output. Score the 16 diagnostic completions in microbatches of eight on v6e-8.
- Include all guard modules in the v6e-8 staged payload and existing file-hash checks.

## Actual axes and batch shapes

Actor/reference: FSDP4 × TP2, EP1. One prompt × eight completions gives eight sequences per actor/reference microbatch. Global batch remains 32 prompts × eight completions. Rollout microbatch remains 16 prompts × eight completions, with four concurrently active sequences.

Requested rollout DP1 × TP2 × EP4 becomes physical mesh:
`data=1, attn_dp=1, attn_dp_expert=1, expert=4, model=2, dcp=1, pcp=1`.
The pinned inference sharding definitions use `KV_HEAD=(model, expert)` and compound `EXPERT=(attn_dp, attn_dp_expert, expert, model, dcp, pcp)`: eight attention-head shards, eight expert-kernel shards, one attention-batch shard. The actual r6 device order was `[0,1,2,3,7,6,5,4]`. Equal chip counts alone do not validate this mapping.

## Training update review

The host adapter uses the pinned Tunix loss/denominator semantics and original Optax transform. Gradients are returned with actor parameter shardings, transferred by logical leaf to CPU, accumulated in FP32, and globally clipped through the original optimizer chain. Updated parameters return to each original actor sharding and update the existing NNX object. Adam moments, schedules and counters remain on CPU. The existing trainer `partial.func.jitted_fn` introspection contract is preserved.

Pinned learner code repeats each prompt contiguously before generation and keeps completion, reward, reference-score and advantage arrays aligned. Actor/reference logprob microbatch size is expanded by the generation count. These source checks and local numerical tests are not full-model TPU evidence.

Pinned vLLM synchronization clears prefix/KV caches, performs strict transfer, refreshes runner `state_leaves`, and reconstructs the cache. The parity guard observes the learner's successful sync; it does not call an extra sync that would incorrectly increment `global_steps` again.

## Validation and limits

Focused results are recorded alongside this report. Tests exercise the real pinned mesh-parser code, reordered eight-device transfers before/after weight replacement, expert output preservation, actor CPU-Adam numerical parity and original mesh/alias preservation, optimizer resume/donation, ownership and parity integration. Existing EP negative controls demonstrate that old per-TP packing produces wrong expert outputs.

Changes are local and have not been deployed or launched. No full-model TPU backward/update, generated-text/reward review or before/after-update logits parity has passed for this corrected eight-device payload. The historical launch validation hashes are intentionally not refreshed by this audit: they cannot authorize the changed payload as a passed TPU smoke. The next operational attempt must bind the complete current payload to fresh validation/ownership/checkpoint evidence; the old r6 receipt must not be reused blindly.

Validation completed: main focused suite **72 passed** (279.10 seconds); final changed-path checks passed (see `final-tests.log`). Python compilation and shell syntax checks passed. `validation.json` binds the reviewed local source hashes; it is not a launch authorization or TPU correctness proof.
