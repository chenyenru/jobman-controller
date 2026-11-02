# Follow-up code review: Gemma4 GRPO smoke

**Follow-up:** All three findings are now repaired in the central-r5 payload. Staging receipts bind file hashes and physical TPU identity; the post-update probe requires successful learner sync without resyncing; EOF fragments are parsed without rewriting. The original review below is historical. Validation: 26 distinct focused regressions pass, including rejection when the learner sync is missing. See `review-fix-runtime-tests.log`, `review-fix-launcher-tests.log`, and `review-fix-sync-guard-tests.log`.

Reviewed the prepared r4 code, captured r3 runtime sources, training lifecycle, transfer/cache path, kernel selectors, retry launcher, and tracked worker output. Three additional defects are reproduced below. This was a review: the runnable payload, launch manifest, controller state, and cloud workloads were not changed. Fixes below are recommendations, not completed changes.

## P1 — Staging receipt can authorize stale worker code

Location: `auto_gemma_v6e32_smoke.py:316–319`.

`payload()` verifies the newly sealed local inputs, but `state['staged']` is only a boolean. After successful staging followed by a pre-dispatch failure, updating and resealing the payload does not invalidate that boolean. The next attempt skips every worker hash check and dispatches the old worker files under the new local proof. This can bring back a kernel/transfer bug that was supposedly fixed. The current controller is fenced in NEEDS_ATTENTION, but its saved `staged` value is still true; it is not bound to any payload digest. No claim is made that a stale launch occurred.

Reproduction calls the real `run_once()` with cloud, ownership, transport, and clock operations mocked. A saved STAGED receipt plus a new validated payload reaches DISPATCHED, launches all eight mock workers, and calls `stage_worker()` zero times. Required behavior is eight worker checks before launch.

Fix: bind the staging receipt to the exact file destination/digest list and immutable TPU identity. Reuse completed staging only for the same proof and placement; otherwise re-run the existing missing/changed-file checks. Keep the single-use DISPATCHING fence.

Evidence: `review_repros.py::test_new_payload_is_checked_after_previous_staging`, `review-launcher-repro.log`. The existing launcher success test explicitly expects an unqualified `staged=True` to skip staging, explaining why it passes.

## P2 — Post-update diagnostic performs a second training sync

Location: `gemma_smoke_parity.py:96`.

The deployed Tunix `RLLearner.train()` already calls `RLEngine.sync_weights()` at the end of a completed global batch, before `close()`. That method both transfers weights and increments `global_steps`. The close-hook probe calls it again. One optimizer update therefore leaves global_steps at two, performs another whole-model sync/KV-cache recreation, and assigns the diagnostic generation metrics to an extra global step. It also probes the redundant transfer rather than the exact transfer the learner just completed.

The reproduction executes the actual captured r3 `sync_weights()` method with only backend/transfer operations stubbed, then installs the real parity wrapper. After the learner-like sync, counters are `(global_steps=1, transfers=1)`; after close they are `(2,2)`, despite optimizer.step remaining one. A smoke-result artifact is still emitted. Captured rl_cluster and rl_learner sources both hash-match r3 runtime provenance.

Fix: record successful learner sync and its measured optimizer step, then run the post-update probe against that synchronized state without invoking sync again. Fail if the expected sync was not observed. Keep diagnostic metrics distinct from training progress.

Evidence: `review_repros.py::test_post_update_probe_preserves_completed_global_step`, `review-runtime-repros.log`. The original integration test uses `sync_weights(): pass`, hiding the actual side effect.

## P2 — Final log fragment is duplicated and its progress fields are lost

Location: `tracked_entry.py:154–155` (combined with the streaming parser at lines130–146).

Every received block is already written to the combined log. `pending` holds only the not-yet-parsed trailing fragment, but at EOF the wrapper writes it a second time and never parses it. If the child prints a final optimizer-step or W&B URL without a newline, the durable log contains it twice and the status record misses both fields. Abrupt failures and subprocess output commonly leave incomplete final lines.

Reproduction runs the real wrapper around a local child emitting `optimizer_step=1` and a W&B URL without a newline. The child succeeds, but observed `(occurrences, optimizer_step, url)` is `(2, None, None)` rather than `(1, 1, expected_url)`.

Fix: share a parser between complete lines and the EOF fragment; parse the remaining bytes once without writing them again. Preserve byte-for-byte child output and atomic final status.

Evidence: `review_repros.py::test_tracked_wrapper_preserves_and_parses_final_fragment`, `review-runtime-repros.log`.

## Additional review conclusions and limits

- Prefix caching is reset and KV buffers are deleted/recreated during the actual parent sampler update. The direct-sync wrapper retains that parent implementation. Missing cache invalidation is not a finding.
- The learner checks the data-producer future after consuming the queue; its producer puts an end marker in `finally`. No missing exception propagation finding was established on this path.
- The resolved actor selects legacy Megablox custom-VJP GMM (`megablox=True`, `use_tokamax_gmm=False`, `use_gmm_v2=False`); inference uses fused EP GMM. The actor backend supports irregular feature tiles, so the 704-width dimension alone is not proof of a tile-divisibility failure. Actual TPU backward behavior remains unverified.
- Actor FP32 expert-output combination versus inference reduction order, and expert-scale placement/rounding, remain numerical validation risks. No additional kernel mathematics defect was established by this review. Existing packing/routing CPU tests do not establish whole-model TPU parity.
- The broader review found no reason to relax parity thresholds, shorten generation, change sampling, or launch production.

## Validation

- Existing kernel-contract, transfer, and parity suites: **35 passed** (`review-existing-tests.log`), four CPU devices.
- Existing launcher suite: **14 passed** (`review-existing-launcher-tests.log`).
- New counterexamples: **three required-behavior assertions fail as predicted**. They are marked strict xfail so the review file documents known defects; `--runxfail` exposes the failures. These are successful bug reproductions, not passing regression tests or completed repairs.

Commands, from `/home/rebecca/grpo-gsm8k-20260912`:

```sh
JAX_PLATFORMS=cpu host-offload-validation/venv/bin/python -m pytest -q kernel-settings-audit-20260916/review_repros.py -k 'not new_payload' --runxfail
/home/rebecca/.venvs/jobman-v4/bin/python -m pytest -q kernel-settings-audit-20260916/review_repros.py -k new_payload --runxfail
```

No real TPU dispatch, checkpoint copy, or scheduler mutation was used. Full-model generation quality, rewards, reference scoring, backward, optimizer progress, and before/after-update numerical parity still require the exact-topology smoke.
