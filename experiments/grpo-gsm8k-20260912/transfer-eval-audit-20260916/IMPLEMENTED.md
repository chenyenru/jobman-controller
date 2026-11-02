# Implementation following the approved audit — 2026-09-16

The audit's proposed fixes are now integrated in the opt-in central v6e-32 smoke
entry. See `../gemma_safe_transfer.py`, `../memory_kind_transfer.py`,
`../gemma_rollout_ownership.py`, `../gemma_smoke_parity.py` and
`../gemma_v6e32_train_entry.py`. The single-host optimizer callable fix is in
`../host_offload.py`. The historical REPORT.md records the earlier audit state.

A further pinned-backend defect was confirmed by executing its actual old-logps
method with a model-less vLLM rollout: generic NNX offloading attempts to sync
empty state. The scoped ownership patch skips those operations only for an
external rollout without an NNX model; missing actor/reference models fail.
It leaves actor/reference offloading enabled and vLLM weights device-resident.

Local regression coverage is recorded in `../MEMORY_FIX_CHECKLIST.md` and this
directory's logs. Native MoE fusion is compared bitwise against the exact pinned
MaxText loader on sentinel tensors. This does not establish real full-model
logit fidelity. The runtime parity gate measures raw sampled-token log
probabilities, not full-vocabulary logits; thresholds are frozen before launch.
Its after-update probe runs before the trainer/logger closes. EOS/shape checks
and restoration of training's original no-logprobs behavior are tested.

The original r1 claim was positively retired as LOST after preemption. Its
receipt and payload manifest are archived. The persistent five-minute watcher
is rearmed for one r2 on eligible central1 v6e-32 capacity; it accepts only
unreserved capacity or this experiment's own pending assignment, rechecks all
workers and exact identity, and refuses ambiguous or duplicate dispatch.
Full-model numerical/memory/generation/reward/backward/update validation is
PENDING, and production is disabled.

The scoring-v2 rescore is VERIFIED_COMPLETE. Base203/50040.6%, SFT208/50041.6%,
zero-shot MATH, unchanged2048-new-token saved generations. Exact manifests,
checkpoint identities, truncation/extraction counts, verified W&B links and
saved outputs are in `/home/rebecca/gemma-eval-rescore-v2-20260916/README.md`.
Historical inference source-provenance gaps cannot be retroactively verified.
