# Follow-up: rollout fast init did not engage (2026-10-22 14:12 attempts)

Evidence: A e6b46d4cfb20 worker-0 log: actor `GRPO_FAST_INIT mode=restore zero_filled=687 ... groups=1 seconds=7.9`,
`GRPO_NO_REFERENCE_MODEL`, vLLM engine at 14:14:24 (2 min after launch, was 31), but then `GRPO_BOUNDED_INIT 1/62`:
the vLLM-side model is on the exact path again.
Cause: vLLM instantiates MaxTextForCausalLM from the separately installed top-level plugin package
maxtext_vllm_adapter (src/maxtext/integration/vllm/setup.py: packages=["maxtext_vllm_adapter"], entry point
maxtext_vllm_adapter:register), a different class object from maxtext.integration.vllm.maxtext_vllm_adapter.adapter,
which install_rollout() patched.
Fix (followup-plugin-class.diff): patch every importable copy, require the plugin copy, idempotent (marker attribute),
log GRPO_FAST_INIT_ROLLOUT_HOOK. Predicate unchanged (layers_\d+ Params; the 655-param coverage log shows the runner
state uses layers_N names). Tests: test_fast_init.py (13 real-JAX CPU tests incl. two new hook tests).
Question: is importing the top-level plugin module at this point (after gemma_direct_sync_guard.install, before the
vLLM engine is created; vLLM's plugin loader later imports the same module and calls register()) safe? Anything else
that would keep the rollout fast path from engaging, or make it zero-fill something not covered by the first sync?
