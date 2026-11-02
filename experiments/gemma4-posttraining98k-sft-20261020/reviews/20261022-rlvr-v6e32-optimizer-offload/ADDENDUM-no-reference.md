# Addendum: no reference model at beta 0 (coordinating session question, folded into this fix)

Question: the plan records reference_model none (beta 0), yet the cold start spent 14.4 min initializing a reference.
Findings (tunix c4ec573d on the workers; MaxText staged source
/tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/maxtext-src/src/maxtext):
- MaxText utils/model_creation_utils.create_models_and_meshes builds the reference unconditionally (from_pretrained),
  train_rl passes reference=reference_model to RLCluster.
- tunix grpo_learner.py:286 computes ref_per_token_logps only `if self.algo_config.beta != 0.0` (else None); the KL
  metric only when beta != 0 (line 218). rl_cluster.py:242-252 accepts reference=None.
- Memory: with rl_offload_to_cpu the reference is offloaded to pinned host at init (A log 12:48:41-45: two models
  offloaded) and loaded to device only in get_ref_per_token_logps (rl_cluster.py:1093/1121), never called at beta 0.
  So it holds ~3.2 GiB/chip of HOST memory, not HBM at the update: dropping it does NOT close the OOM margin.
Change (addendum-*.diff): gemma_bounded_init.install_no_reference() wraps create_models_and_meshes: at grpo_beta == 0
(and not load_checkpoint_only_once) build only the actor via from_pretrained and return (None, actor_mesh, actor,
actor_mesh, rollout_mesh); otherwise the original. The entry calls it right after importing train_rl; validate_config
already rejects beta != 0. train_rl's other reference uses are debug display (debug off) and the
load_checkpoint_only_once check (False).
Test: tests/test_fast_init.py::test_no_reference_model_at_beta_zero (real JAX CPU).
Question: any path that needs the reference (role mesh, checkpoint restore of A's step-45 RL checkpoint saved while a
reference existed, inference_worker, intermediate cache, serial residency)? Any semantic change at beta 0?
