# Gemma central r2 correctness investigation — 2026-09-15

W&B: https://wandb.ai/yec01764/gsm8k-grpo-maxtext-tunix/runs/lxbgoaiw

## Output source

Physical worker 0 of `rebecca-jobman-us-central1-b-v6e32-two-20260914-2`,
project vision-mix, zone us-central1-b:
`/home/rebecca/grpo-gsm8k-20260912/gemma4-rlzero-central-grpo-smoke-r2.completions.jsonl`.
This is the completion audit, not W&B output.log. It contains prompts, gold
answers, completions, rewards, and extraction results. Sampled text was
nonsensical; all 128 audited completions failed extraction.

## Confirmed converter dispatch defect

Read directly from installed worker-4 source:

- MaxText `MaxTextVllmSampler.__init__` stores `_converter` and `converter`.
- Its `update_params` delegates to `super().update_params` without calling
  the stored converter. Unrolling only happens when `_converter is None`.
- Installed Tunix `generate/vllm_sampler.py:185` has no converter branch;
  it uses generic mapping/direct transfer. `load_checkpoint` calls the same
  update method.
- Thus `use_weight_converter=True` did not actually invoke the configured
  Gemma4MaxTextToVLLMConverter. Generic mapping transfer does not enforce
  coverage of every destination parameter.

This proves a dispatch defect, not yet which tensors were numerically wrong.
Checkpoint-to-rollout numerical parity has NOT passed.

## Backend clarification after cache cleanup

The saved r2 YAML explicitly selects `MaxTextForCausalLM` and supplies
`vllm_additional_config.maxtext_config`. Therefore the native-HF Gemma
converter is not the appropriate repair for this run. Inspect the direct
MaxText transfer and scanned-layer unrolling/coverage first. The prior
description of a generic *mapping* fallback was too specific: installed
Tunix selects mapping OR direct transfer according to its resolved config.
The source defect (a stored converter is never invoked) remains established,
but its effect must be verified on this actual target backend.

## Native-vLLM expert-layout risk (not established as this run's cause)

The Gemma converter hard-codes GMM_TP with w13_reorder_size=TP. Installed
process_moe_weights uses a different GMM_EP branch with reorder_size=1.
The run uses EP16/TP2. Verify the actual runtime backend and compare native
loader expert layout before enabling the converter. Do not enable it unchanged.
Destination state is NNX: preserve its exact leaf paths and Variable objects;
do not assign a flat dotted-key dict through nnx.update blindly.

## Actor memory

Worker 4 (JAX process 0): jit__train_step needs 17.97G, with 16.29G reservable.
This is TPU HBM exhaustion, approximately 1.68G short, not host OOM.
The previous fixed 256-block KV allocation solved cross-worker cache shapes,
but did not prove actor memory fit. Reducing excess fixed cache capacity is
a candidate, not a verified fix; preserve prompt512/new2048 and batching.
Microbatch1 would reintroduce expanded-batch/FSDP16 indivisibility.

## Required next gates

1. Explicit converter dispatch, full destination coverage, shape/dtype checks,
   expert-backend-correct layout, and verified post-reshard values.
2. Same-token pinned-HF / restored-MaxText / rollout logit or output comparison.
3. Inspect generated text and reward behavior.
4. Measure HBM retention and run one complete exact-topology optimizer update.
5. Only then launch the approved 225-update run.

No fix was deployed and no replacement run launched in this investigation.
Local edits were interrupted twice by ENOSPC: root filesystem 49G/49G used.
Only this turn's disposable source extract and failed empty candidate file
were removed. Other project data was left untouched.

Follow-up cleanup: `uv cache clean --cache-dir /home/rebecca/.cache/uv`
removed 15,415 re-downloadable cache files (663.7 MiB). Installed environments,
model assets, checkpoints, and logs were not targeted. Available disk remained
low (273 MiB at the post-cleanup check).

A subsequent SSH diagnostic returned NOT_FOUND for the exact authorized
central TPU VM. Direct queued-resource describe confirmed the same nodeId,
v6e-32, and us-central1-b, with state WAITING_FOR_RESOURCES and a new
createTime of 2026-09-15T08:31:38.902807953Z. No VM exists for live parity or
memory testing currently; this investigation did not recreate that resource.

The read-only saved-source audit passed execution and reported:
explicit_converter_call=false; unroll_gated_on_absent_converter=true;
source SHA256 82739d414d5f2a896838b9c1025545a91168cc8b82b225f7d0a59e9125d598b7.
This audit is not a numerical parity pass.

## User-selected replacement ending in -1

Target: us-central1-b-v6e32-two-20260914:0,
TPU rebecca-jobman-us-central1-b-v6e32-two-20260914-1.
Board initially reported READY/ACTIVE and unreserved. The UI verification
timed out during its 20-second cloud check. Existing operational preflight
with a 90-second cloud bound reached SSH verification and found missing trust.
An exact-target first connection (accept-new, never replacing known keys)
reached worker 0; the other seven public endpoints timed out on port 22.
A worker-1 internal-address test also timed out on port 22. The installed TPU
SSH client does not advertise an IAP tunnel flag.

Stopped only this task's stalled SSH/staging process trees. No launch or
staging-completion receipt exists; no claim was transferred. No training or
checkpoint conversion started. Readiness is not being characterized as busy:
the concrete blocker is inability to verify/access every worker.

Prepared central1-specific runtime-only entry/launcher, preserving same-region
checkpoint reuse and tracked logs. Shell syntax/Python compilation passed.
Added an opt-in direct-MaxText Gemma structural-unroll/coverage guard; four
focused unit tests passed. It is NOT installed into the trainer and has NOT
passed numerical parity. Production remains prohibited until live checks pass.

## 2026-09-18 current-node repair
Verified installed Tunix still omits converter dispatch while MaxText suppresses unroll when converter exists. Repaired smoke entry uses gemma_direct_sync_guard; coverage fails closed. Added completed-rollout KV release before actor backward and reinitialization before reuse (no batch/token/threshold changes). Six focused regression tests passed; remote schema/tokenizer/import preflight passed. R3 dispatched on original eight-worker claim; numerical parity/text correctness and optimizer-memory fit remain unverified.
