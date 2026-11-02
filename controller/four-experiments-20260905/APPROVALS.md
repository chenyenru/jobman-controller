# User approvals — 2026-09-05 15:25 UTC

## 2026-09-07: explicit single-host recovery validation approval

The user answered **yes** to uploading full model/optimizer validation
checkpoints to `gs://rebecca_east5/qwen3vl-geo3k/validation-v6e8-20260907`
and the corresponding `validation-v6e8-20260907-restored` prefix, with all
reads and writes confined to us-east5. Before launch the bucket reported
`US-EAST5` and the exact target
`rebecca-jobman-refresh-extra-east5b-v6e8-x2-20260905-r1-2` reported READY,
v6e-8, in us-east5-b. The validation service is
`geo3k-v6e8-restore-validation-20260907.service`.
This approval is not evidence of successful checkpoint publication or restore.

## Verified publication — 2026-09-05 21:41 UTC

The step-20 full-state archive (19,106,621,440 bytes) was published privately
to the approved repository at commit
`d9d13ec7cca8f3e932c98f27d7a5c7717f9703bd`.
Verified SHA-256:
`70c9d5aa6437f87a5dfdc7504fd3fc6a5006b4ff815f10307cf4a7cd238b1bca`.
The controller receipt is
`geo3k-fleet-recovery/latest-hf-production-receipt.json` under Jobman state.
This proves publication, not restored training or current TPU availability.

The subsequent shared-inference approval permits restarting only exact
OLMo evaluator processes, preserving completed predictions and using the
documented chunk-based seed-0 sampling schedule for remaining chunks.
It supersedes the independent full-evaluation replica layout described below.

## Update — 2026-09-05: optimizer transfer through Hugging Face

The user subsequently answered **yes** to creating and using the exact private
repository `dureduck/qwen3vl-2b-geo3k-full-state-20260905` for full optimizer
recovery checkpoints. The destination-specific approval gate is satisfied.
This authorizes private checkpoint publication and recovery through this repo,
not making the optimizer state public. Publication success still requires
verification; approval itself is not a durable HF receipt.

The user explicitly requested uploading the Qwen optimizer checkpoint to
Hugging Face and downloading it in Asia, and splitting capacity between
training and inference. This supersedes the earlier restriction below on
Hugging Face optimizer transfers. The full production recovery archive is
private; the existing OLMo model repositories remain public. Verify the
production receipt, immutable HF commit, archive digest and restored full
state; never substitute a validation checkpoint or pretrained restart.

Any GCS read needed to publish this archive must occur in the bucket's
verified source region. The subsequent explicitly authorized transfer is
through Hugging Face, not a cross-region GCS copy. Asia workers must download
the checkpoint from Hugging Face and must not access the us-east5 bucket.
No TPU stop/delete or unrelated-workload interruption is authorized.

Asia queue slots 0/1 are reserved for one Qwen training owner and recovery
standby; slots 2/3 for OLMo20 and slots 4/5 for OLMo40 inference. Asia inference
uses separately identified, partitioned hardware replicas because existing
canonical evaluation caches bind another hardware layout. Replica progress
must not be added to canonical progress. Fresh readiness, occupancy and
atomic ownership checks remain mandatory before any launch.

## Earlier approvals (retained for provenance)

The user explicitly answered yes to both requested operations:

1. Deploy private Qwen training source to Europe TPU-local disks.
2. Save full Geo3K model/optimizer checkpoints to the private regional
   `gs://rebecca_east5` bucket for same-region recovery.

The user restated that **cross-region GCS bucket transfers are strictly
prohibited**. This approval does not authorize any bucket payload to leave
its region, including via a controller, VM, or alternate transfer tool.
Unknown or mismatched region metadata must fail closed before payload I/O.
Public models/datasets continue to download directly from Hugging Face to
local disk. Source deployment uses direct local-disk-to-local-disk transfer,
never a GCS staging bucket.

The user subsequently explicitly allowed Hugging Face model uploads and
downloads across regions, including when the Hugging Face serving region is
unknown. Transfer models directly between local disk and Hugging Face; this
does not permit cross-region GCS staging or relaying bucket payloads through
another service. The requested OLMo3 step-20/40/80 models remain public on
Hugging Face. This clarification does not authorize publishing arbitrary
private checkpoints or uploading optimizer state to Hugging Face.

Approval is not proof of runtime readiness or successful recovery. At the
fresh 15:25 check, the original Geo3K producer was NOT_FOUND, its queued
request was PROVISIONING, and the Europe replacement was CREATING. No
checkpoint upload occurred before approval, so earlier TPU-local checkpoint
or validation observations cannot be reused as proof that data survived.
The worker production-authorization marker must not be created until the
required new durable-recovery validation actually passes.
