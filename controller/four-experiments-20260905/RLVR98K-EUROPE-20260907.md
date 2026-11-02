# Independent Europe v6e-32 RLVR

User authorization (2026-09-07): run OLMo 3 Base / PostTraining9.8k /
RLVR GRPO on the selected Europe v6e-32. Prefer a usable v5p-128 checkpoint;
if unavailable or incompatible, an independent step-zero run is authorized.
The original v5p-128 experiment must remain undisturbed.

## Checkpoint decision

The original experiment's registered production attempt list was empty at
inspection. Its current 9.8k validation controller log records a staging
failure, and the plan has no production-validation receipt. There is no
verified production checkpoint to import. This does not prove that arbitrary
v5p checkpoints are intrinsically incompatible; cross-topology full-state
restore has not been validated. Proceed with the authorized independent run.

## Identity and locality

- Experiment: `olmo3-base-posttraining98k-rlvr-europe-v6e32-20260907`.
- TPU: `rebecca-jobman-refresh-failed-europe-v6e32-x1-20260905-r1-1`.
- Resource: `refresh-failed-europe-v6e32-x1-20260905-r1:0`.
- Region/zone: `europe-west4` / `europe-west4-a`.
- Exact target API described READY v6e-32 with eight endpoints. This is not
  proof of worker idleness; fresh all-worker ownership checks remain required.
- Bucket metadata verified `rebecca_europe_west4` in `EUROPE-WEST4`.
- Download pinned base weights and dataset directly from Hugging Face to
  TPU-local disk. Do not access East5 checkpoint payloads from Europe.
- If a future model transfer is needed, user authorizes upload from source
  compute to private Hugging Face, then direct download on target compute.
  A weights-only upload is not a full-state optimizer/data/RNG resume.

## Recovery and storage

Separate experiment, attempt, checkpoint and private final-model namespaces.
Only v6e-32 is eligible for recovery. Durable checkpoints remain regional and
must pass full-state continuation validation. No automatic topology change or
step-zero restart after recorded progress. Preserve the existing 25-update
durable cadence: immutable checkpoints and deterministic marker metadata
avoid recurring object listings while retaining bounded Spot recovery loss.

Registration/assignment is not production progress. Require the exact
dataset/artifact-bound eight-worker validation receipt before production.

## Implementation and routing

Europe-specific runtime, capsule, validation, recovery and fleet routing are
implemented. Initial combined controller integration tests: 86 passed;
additional exact-request dispatch and multi-plan tests: 18 passed. Runtime
port suites: 69 passed, 1 skipped; finalizer privacy tests: 6 passed.
The final artifact is source/config revision `rlvr98k-artifacts-europe-v6e32-20260907-r2`
with the unchanged launcher artifact from r1. Existing v5p launch artifacts
were not rewritten. Europe publishing checks private repository visibility
before uploading any weights.

Board request `25db363156ea44ee8c95079f56088e7d` was APPLIED by the scheduler
after fresh routing checks. Its identity-bound mapping supersedes the old
Europe SFT spare assignment. Active East5 SFT and v5p RLVR are preserved.
Production validation and optimizer progress must be checked separately.

Handoff: the existing fleet pass still owns the shared controller lock;
explicit Europe-only dispatch attempts correctly refused concurrent launch.
No Europe hardware-validation context or production optimizer step was
verified at handoff. The persistent fleet adapter will reconsider the applied
Europe mapping; do not bypass the lock or report assignment as active training.
