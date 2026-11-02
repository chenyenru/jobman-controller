# train_step audit — 2026-09-16

Scope: live Europe v6e-8 host-offloaded GRPO smoke. No changes made to the running worker or its recipe.

## Finding: BF16 weights discard small Adam updates

The selected optimizer uses ordinary Optax AdamW on BF16 model parameters. There is no FP32 master parameter copy. `GradientAccumulator` sums in FP32 but casts the averaged gradient back to parameter dtype; the host adapter also preserves BF16 weights. At the configured learning rate 5e-7, a nonzero first-step update (~-4.99e-7) is rounded away when added to representative BF16 weights 1, 0.1, 0.01, and 0.001. This is inherited from the ordinary trainer, not introduced by host offloading. Adam moments also initialize from parameter dtype in this optimizer factory (both BF16 in the probe).

This establishes lost small updates, not the fraction of this checkpoint's weights that will change. No claim is made that every weight is frozen. The real model's before/after parameter deltas have not been measured. FP32 master parameters (or a validated residual/stochastic rounding scheme) would preserve small updates across steps, but require a separate memory, checkpoint, and numerical validation before adoption.

The current smoke checks optimizer step == 1 and successful learner weight synchronization plus pre/post inference parity. Those checks can pass even if parameter changes are rounded away. Treat successful execution as insufficient evidence of effective learning.

## Verified implementation relationships

- Live `tunix/host_offload.py` equals the local audited file byte for byte.
- Live `PeftTrainer._train_step`, `PeftTrainer.train`, and accumulator add/get/reset match the pinned numerical reference by AST.
- Backward differentiates the unreduced GRPO sum. CPU accumulation adds that gradient and the nonempty-sequence denominator. Normalization occurs once, before global clipping and Adam.
- The trainer increments its microbatch counter before checking modulo accumulation depth. Depth 32 updates after the 32nd microbatch; intervening microbatches retain actor weights.
- Updated parameters are restored using each original parameter's complete NamedSharding, rather than flattening/reinterpreting TP/DP/EP indices. This preserves logical parameter placement; TPU kernel correctness still needs the exact-topology smoke.
- The first one-step schedule learning rate is nonzero: integer warmup is zero. The observed BF16-stored rate is approximately 4.99189e-7.
- Completion scoring uses logits shifted by one token and completion-only labels, with rollout temperature. When old log probabilities are absent in this one-iteration synchronous recipe, the loss uses stop_gradient(current log probabilities); weights remain fixed during accumulation.

## Focused tests

`test_train_step_grpo_audit.py` extracts the live GRPO function and reduction/KL helpers; only model log-probability computation is replaced by a tiny differentiable model. It compares loss/gradients against an independently expressed clipped GRPO objective, then compares original versus host-offloaded trainer state across 32 microbatches in FP32 and BF16. Inputs exercise positive/negative advantages, clipped/unclipped ratios, unequal response lengths, and empty rows. It checks parameters, Adam state, accumulator state, step count, reset, and restoration sharding.

These are eight-CPU-device numerical tests, not a full Gemma TPU backward test. Toy batches contain 16 rows; the deployed microbatch contains 8 generated sequences. The optimizer used for host-versus-original comparisons deliberately has a larger learning rate and nonzero decay to expose update differences; the separate precision probe uses the configured 5e-7 optimizer settings.

Test outcome: **3 passed** in 295.68 seconds (one upstream JAX deprecation warning). Both 32-microbatch comparisons passed, and the configured-optimizer precision probe reproduced the lost updates. See `tests.log`.
