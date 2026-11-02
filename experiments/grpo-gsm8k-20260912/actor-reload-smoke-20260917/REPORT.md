# Actor reload toy smoke

Result: **2 passed in 36.21 seconds**. Warnings are upstream NNX deprecations.

Executed extracted pinned Tunix `_maybe_load_model_from_cpu`, `_put_model_on_memory_kind`, `_update_models_sharing_weights`, `put_params_on_memory_kind`, and `VllmSampler.update_params`, with the deployed ownership/direct-sync wrappers and corrected strict transfer. The pinned MaxText unroll/coverage helpers also ran. Source hashes are in sources.json.

Eight CPU devices represent actor FSDP4/TP2 and inference expert4/model2 meshes. One full-attention layer contains deterministic FP32 K/V tensors at the exact failing dimensions: (2816,2,512) -> (2816,8,512). No model forward, prompts, generation, backward, optimizer, or TPU workload was launched.

Both natural and reversed inference device order passed. Checks covered:
- actor pinned-host -> device reload with unchanged values and intended shardings;
- sharing-map dispatch into the actual sampler update method;
- exact fourfold contiguous K/V-head repetition and destination sharding;
- tied target/current-actor buffer preservation;
- old destination buffer deletion and model-runner leaf refresh;
- prefix-cache reset, KV-cache deletion, and reinitialization call order.

Negative control: disabling only the new mapped-axis recognition reproduces the original Unapproved parameter shape change error through the same lifecycle, before parameter destination deletion. Restoring the fix passes.

Harness limits: engine/sampler constructors are replaced with minimal containers; vLLM cache RPCs are recorded stubs, and the reshard transport uses jax.device_put. Numerical/metadata paths run real pinned methods but not a serving process or TPU backend. This demonstrates the reload/transfer fix on the toy; it does not establish full Gemma HBM fit or TPU runtime success. No remote deployment or restart performed.
