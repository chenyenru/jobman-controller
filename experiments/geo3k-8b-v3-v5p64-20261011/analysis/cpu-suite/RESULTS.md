# C6: CPU test suite, branch geo3k-v3-opt-20261012 @ 6bd23eb vs v3 base 9508094 (worker 7 CPU, 2026-10-12)

- Branch: 361 passed, 16 failed (9 test ids), 12 skipped; grad_sharding_test (fake 8-device mesh, run alone): 3 passed;
  paged_decode_test (Pallas interpret mode, very slow on CPU, paged decode unused in production): run separately.
- Base 9508094: tests/grpo_core_test.py did not even collect (a test inserted under another test's @parametrize);
  with --continue-on-collection-errors: 276 passed, 15 failed, 1 error.
- Every branch failure also fails on the base (pre-existing): chartqa_lmms_scorer goldens, vero config parse,
  4 mathvision tests (missing data files), 2 vision_ownership tests (ModelConfig has no stable_parity_math), and
  grpo_core test_restore_rejects_bad_optimizer_counter_before_mutation (stale mock: the test does not mock
  ocp.PyTreeCheckpointer().metadata, which restore reads since the gs:// epath change). None touch today's changes.
- test_actor_vision_alignment_accepts_two_image_owners fails on base and passes on the branch (per-row target).
- paged_decode_test.py (run separately): 2 passed, then the 7200 s timeout expired (Pallas kernels in interpret mode on
  CPU). Paged decode is off in production (QWEN3VL_PAGED_DECODE unset) and grouped decode rejects it explicitly; today's
  changes do not touch paged_decode.py. Not counted as a pass; documented as not run to completion.
- Later additions (dev-opt3 after 6bd23eb, CPU, worker 7): nonfinite_probe_test.py 4 passed (incl. the lagged path
  catching a device NaN one micro-step late), remat_mode_test.py 5 passed.
