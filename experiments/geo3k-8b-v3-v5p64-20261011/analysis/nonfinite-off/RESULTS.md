# QWEN3VL_DEBUG_NONFINITE=0 (no per-micro-step probe sync), merge-candidate flags at mb1 (2026-10-12 11:40-12:12 UTC)

Same as integ-timing/attempt5-mb1-candidate except the per-micro-step jax.device_get of the NaN probes is off.
Code: dev-opt3 incl. all review-1 fixes (runner 19df8050b699, model 5f74141c1f2b, sampler 7959a2970564, tracking 042cfd9fc770).

- Finite on all 8 hosts for 8 updates (the per-update finite gate still checks loss, grad norm and ratios before every
  apply); the dynamic-sampling run's step-1 NaN did not reproduce, including update 1.
- Warm updates 56.5, 60.1, 58.6, 63.1, 61.0, 59.3, 63.7 s (median ~60.1) vs 63.5-70.0 (median ~66.5) with the sync:
  -10% on the training phase. Per-micro "dispatch" now absorbs the wait (~550-600 ms): the host runs ahead until the
  device queue applies back-pressure, so the TPU no longer idles while the next micro-step is built and dispatched.
- Importance ratios (rollout sampler vs actor, update_check, sufficient-statistic mean): mean 0.99995-1.00008;
  per-update min 0.017-0.28, max 2.5-7.4.
- Caveat: absence of the old race in 8 updates is evidence, not proof; the update-level gate prevents applying a
  non-finite update either way.
