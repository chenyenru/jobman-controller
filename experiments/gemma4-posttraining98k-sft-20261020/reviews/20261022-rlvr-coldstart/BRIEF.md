# Quick read-only review: cold-start cut for the pt98k RLVR runs A/B/C (2026-10-22)

READ-ONLY. Do not modify files, run workloads, contact services or cloud APIs, or open credential files.
Static review; you may run the CPU tests listed below.

## Goal (user: "yes, pursue the cold-start cut")
Launch to first optimizer step on a fresh v6e-32 takes ~65 min; today's spot slices lived 26-69 min. Cut it without
changing experiment semantics (recipe, data order, batch, precision, restore checks), with no cross-region copies,
minimal GCS Class A operations (deterministic names, no listings, create-once), and a stale/mismatched cache never
used silently.

## Measured baseline (run B attempt a4683ff816be, worker-0 log: .../pt98k-sft103-rlvr-beta0-20261020/failures/a4683ff816be/worker-0.log)
- 10:07:21-10:21:11 actor bounded init, 121 groups (each re-traces/compiles the full 26B initializer); checkpoint load
- 10:21:30-10:35:44 reference bounded init, 121 groups; checkpoint load
- 10:36:17-11:06:47 vLLM-side MaxText model bounded init, 62 groups (load_format=dummy), silent
- 11:06:47-11:12:18 vLLM warm-up compile (311 s); 11:12 Adam init

## Changes (diffs here vs live code; new files in new/; dev copy /tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/dev/A)
1. gemma_bounded_init.py (new/gemma_bounded_init.py; diff gemma_bounded_init.py.diff): fast init. Only inside two
   contexts and only for nnx.Param leaves of the replaced set, fill zeros instead of random values:
   - from_pretrained with config.load_parameters_path (MaxText model_creation_utils.from_pretrained deletes every
     weight-like leaf right after creation and restores it from the checkpoint; custom_linear exception kept);
   - the vLLM adapter's load_weights under load_format=dummy: Params under layers_N, the exact set
     maxtext_vllm_rollout.validate_direct_sync_layer_coverage enforces at the first actor->rollout sync (raises before
     any rollout). Embeddings / non-layer params are NOT coverage-checked, so they stay exact.
   Everything else (RngState, Cache, non-Param variables, non-layer rollout params, any other model) goes through the
   unchanged exact path (full initializer re-traced, same RNG sequence). install_rollout() runs after
   gemma_direct_sync_guard.install() and refuses to arm without it.
   MaxText source (staged): .../pt98k-sft309-rlvr-beta0-20261020/source.tar.gz, extracted at
   /tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/maxtext-src/src/maxtext
   (utils/model_creation_utils.py from_pretrained ~L900-1180; integration/vllm/maxtext_vllm_adapter/adapter.py;
   integration/vllm/maxtext_vllm_rollout.py validate_direct_sync_layer_coverage ~L300).
2. compile_cache.py (new): regional persistent compile cache. JAX 0.11.0 writes cache entries only from process 0
   (jax/_src/compiler.py _cache_write; wheel extracted at
   /tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/jax0110/x/jax/_src). After the
   attempt's first optimizer step the controller has worker 0 tar its attempt cache dir and create
   gs://rebecca_east5/gemma4-posttraining98k-rlvr/compile-cache/<key>/<run>.tar once (if_generation_match=0, sha256 in
   metadata). At launch the controller picks ONE artifact (own run, else a sibling under the same key; direct
   get_blob metadata reads) and passes generation/size/sha256 in env GRPO_COMPILE_CACHE; every worker restores it
   before the ready barrier (prepare_and_run.sh) or exits 86 (no worker enters JAX collectives). A failed restore
   marks the key bad and is never a layout failure. exec_plan.py keeps the per-attempt dir (jax-cache-<run_id>).
3. controller.py: compile_cache_key / compile_cache_choice / publish_compile_cache / compile_cache_failed; launch
   injects the choice; observe_attempt publishes after first progress; finish_exited_attempt classification.

## Tests
- Run dir (jobman venv): /home/rebecca/.venvs/jobman-v4/bin/python -m pytest -q test_compile_cache.py test_controller_recovery.py (from the dev copy A)
- Real JAX/Flax CPU: XLA_FLAGS=--xla_force_host_platform_device_count=4 FAST_INIT_RUN_DIR=<dev A>
  /tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/jaxcpu/bin/python -m pytest -q -p no:cacheprovider new/test_fast_init.py

## Questions
1. Can the fast init change any value that is actually used (trainer or rollout) vs today? Any leaf zero-filled that
   is not replaced before use (checkpoint restore / first sync)? Is warm-up on zero layer weights safe?
2. Multi-host compile cache: can hosts take different cache-hit paths (divergence/hang)? Partial/corrupt entries?
   Is restore-before-barrier sufficient? Anything that makes a stale cache be used silently?
3. GCS: same region only, create-once, no listings, Class A count. Any credential or scope issue?
4. Controller: blocking tick (publish up to 900 s), failure classification, interaction with the layout guard and
   the pool. Anything that could stop or disturb a running attempt?
5. Anything that should block deployment.

Answer: "Blocking issues: yes/no", then numbered findings with file:line, severity, concrete failure scenario. Short.
