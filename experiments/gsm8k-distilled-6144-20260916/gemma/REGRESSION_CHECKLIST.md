# Gemma synthetic-CoT SFT launch/recovery regressions

Before any launch, also audit prior Gemma/MaxText failures recorded in /home/rebecca/grpo-gsm8k-20260912. This checklist does not replace that history or exact-topology smoke.

- Preserve all 7,455 source reasoning traces and the single deterministic padding duplicate; no truncation at 6,144 tokens.
- Completion-only loss, no packing, fixed seed42 shuffle, batch32 and four accumulation microbatches.
- Require native full model, optimizer, exact recipe/data hashes, optimizer step, and consumed microbatches; reject model-only or changed data-position restores.
- Never use GCS/gcsfuse tree walks; require a known local filesystem before checkpoint enumeration.
- Reject symlinks/path traversal/duplicate manifest entries and changed object generations.
- Publish immutable files with checksum checks; commit only after all uploads verify. Reuse identical interrupted uploads; fail on conflicts.
- Require authenticated compute region and exact single-region east5 bucket before remote checkpoint operations.
- Restore only a pinned manifest into a fresh local destination under the exclusive workload lock; keep incomplete restore data distinguishable from a complete checkpoint.
- Do not confuse CPU fixture success with full-model memory fit or exact-TPU optimizer/text/reward validation.
- Do not launch using the old availability-only timer as if it implemented staging or recovery.
- Test environment: system Python3.10 lacks ensurepip; partially recreating a venv with Python3.12 can leave mixed interpreter symlinks. Use the isolated uv-created checkpoint-test-venv and record resolved dependency versions. This test environment is not a production runtime.
- Smoke and restore-smoke metrics must use their explicit WANDB_RUN_ID as the trainer run name; never inherit the production recipe display name.

- Device ownership: accept fuser exit 1 only with empty stdout and stderr, and exactly eight distinct character devices. Permission errors and sudo failures are inconclusive, never idle. Preserve separate all-worker/process and claim checks.
- Launch evidence: reject future/nonfinite timestamps and evidence older than 120 seconds. Require the pinned sealed manifest and all file hashes; an empty or partial hash map is invalid.

- Pinned Tunix c4ec573 uses Orbax v1 `_checkpointer` and `checkpointables_metadata`, unlike the older vendor fixture. Validate full model/optimizer restore against the exact pinned source and reject missing/partial state on both APIs.

- Optax MultiSteps owns this recipe's four-microbatch accumulation. The pinned native accumulator otherwise allocates a redundant model-sized FP32 tree. Use the hash-gated empty native accumulator only with the fixed-microbatch direct-update path, and reject native add/get/reset. CPU fixture must leave weights unchanged for three microbatches and match the mean-gradient update on the fourth; full TPU smoke remains required.

- Runtime build: old uv download catalog cannot locate captured Python 3.12.14; isolated uv 0.12.15 resolves it. Preserve captured package versions. Tunix c4ec573 metadata excludes JAX 0.11 although the captured runtime uses 0.11.0; record this conflict explicitly and do not erase package metadata or call CPU fixtures full compatibility. Bound trainer import validation and retain stack captures when initialization exceeds the bound.

- Worker dispatch must match the exact run/resource/cloud-node/create-time and restore phase in fresh evidence. Keep a permanent O_EXCL phase marker and worker lock; ambiguous attempts are inspected, never automatically reset. A worker guard does not acquire a controller claim or establish fleet-wide exclusivity.

- Pinned Tunix logs the pre-update zero-based metric index after incrementing train_steps. Report ctx.train_steps as completed optimizer progress and reject inconsistent indices; verify initial step 1 and restored step 2. Never count metrics index 0 as a completed-update result.

- [x] Periodic checkpoint callback: enforce completed update index, reject duplicate/skipped events and duplicate hook installation, preserve metrics callback, propagate durability failure. Twelve focused local tests passed; production entrypoint and TPU smoke remain pending.

- [x] Preparation pipeline stops on adapter failure, follows prepare/stage/install/bootstrap order, and refuses repeated/ambiguous setup dispatch (3 local tests). No TPU validation.

- Central multiworker runtime: completed 8/8 pinned installs. API BrokenPipe during worker2 staging was recovered by isolated --worker 2 retry; preserve other setup services and single-use markers.

- Central v6e32 uses accumulation=1: pass it explicitly to data-resume validation; legacy default4 corrupts consumed-microbatch interpretation. Local rejection/acceptance checks passed.
- Central native checkpoint must include model_params and optimizer_state; all eight writers close before regional immutable receipt. TPU durability/restore validation still pending.

- Central launch adapter must resolve FSDP32, accumulation1, global batch32, steps233, central base/output paths from actual shell CLI; local expansion check passed. Eight-worker config preflight and one-use tracked smoke dispatcher implemented; TPU results tracked separately.

- Central preflight r1 failed because str(dtype) is not a canonical precision name. Normalize resolved dtype objects with numpy.dtype(...).name; retain bfloat16 requirements. Failed r1 worker logs preserved; r2 uses a new resolver file and tracked job.
