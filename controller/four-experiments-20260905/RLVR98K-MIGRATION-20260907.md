# RLVR PostTraining9.8K migration

Explicit user request: change the existing selected v5p-128 RLVR experiment
from PostTraining8.8K to PostTraining9.8k. No other TPU assignment is changed.
Historical experiment ID `posttraining88k-rlvr-grpo-20260905` is retained to
preserve board/history linkage; the displayed name and scientific inputs are9.8K.

- Dataset `dureduck/PostTraining9.8k` at
  `e714a7fec65d4548650cffe42fc5177fd266684f`.
- Parquet SHA256 `944e5d13bd07051965a23a40413f8f6ba1b13a80341ed1ce5505e5389806b469`.
- 9,888 unique rows; global prompt batch8; four rollouts per prompt;
  1,236 optimizer updates; no repeated padding example.
- TPU-local CPU measurement verified every row has a reference answer and
  measured maximum rendered prompt1612 using the pinned Think-SFT tokenizer.
- Existing v5p-128 training mesh4,2,1,2,4 and completion cap1792 remain.
- New immutable artifacts: `rlvr98k-artifacts-v5p128-20260907-r1`.
  This directory also preserves the prior8.8K plan.
- New checkpoint namespace:
  `gs://rebecca_east5/afterpretraining/rlvr/olmo3-base-posttraining98k-20260907-r1`.
- Final model destination:
  `dureduck/Olmo-3-7B-PostTraining9.8K-RLVR-GRPO`.

The old validation failed before optimizer progress because the SSH shell
could not raise its hard open-file limit. Validation and production now use
the system service manager to set LimitNOFILE1048576 before dropping to user
rebecca. A live CPU-only proof on worker0 returned UID2006 and soft/hard limits
(1048576,1048576), exit0. This proves the limit-setting mechanism, not model
training correctness. Workload execution is not root.

New dataset-bound full-state hardware validation remains mandatory. Neither
the old8.8K receipt nor checkpoints may authorize or resume the new recipe.
Do not mark production running until real training ownership/progress exists.
Tests:186 passed,12 skipped,14 subtests across RLVR/runtime/controller/fleet.

Live handoff: new validation service
`jobman-rlvr-validation-03cde760347d067b09f1189b.service` is active after the
existing scheduler pass dispatched it. No production optimizer step is yet
verified. Context/log directory:
`/home/rebecca/.local/state/jobman/rlvr-hardware-validation/03cde760347d067b09f1189bbf6c0bec3a0a18d866b8aba9cc4878a14a8efa5c`.

Storage retains25-update durable full-state checkpoints, deterministic object
names and metadata reads instead of listings. Transient logs stay local. All
checkpoint payload access must remain exactlyus-east5. The private9.8K payload
was downloaded directly to the selected TPU, not proxied by the controller.

Spare-resource allocation is awaiting individual user choices. All registered
inference experiments were completed at the audit; do not fill idle resources
by duplicating completed evaluations. Do not move the active OLMo9.8K SFT run.
