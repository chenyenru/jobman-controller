# Gemma4 synthetic-CoT SFT — preparation status

Authorized model: google/gemma-4-26B-A4B only, from base step0.
Dataset: camel-ai/gsm8k_distilled, pinned revision8bcb2469f88500aa997f70624aad7db76c2a1021.
Sequence length6144, one epoch, seed42, completion-only loss, no packing, learning rate1e-5, global batch32, 233 planned optimizer updates. Proposed topology: east5 single-worker v6e-8, FSDP8/TP1, four accumulation microbatches. No fallback topology or shorter sequence length authorized by this preparation.

## Verified

- 7,455 unique nonempty source reasoning traces; all retained, including529 prior-authorized flagged rows.
- One deterministic padding duplicate:7,456 training records.
- Full rendered synthetic reasoning and final answers preserved by Gemma chat template.
- Maximum5391 tokens; zero rows truncated at6144. Source/output hashes in gemma/data/manifest.json.
- Eight deterministic data-resume guard tests pass.
- Native Tunix CPU checkpoint test restores model and Adam/MultiSteps state and produces an identical next update; see gemma/checkpoint-validation.json. Tiny CPU fixture only.
- Prepared one-update smoke with original233-step LR schedule, full resolved-config recording, strict model/optimizer restore, data-position guards, and tracked worker wrapper. Production deliberately blocked until its prerequisites pass.

## Actual operational state

Experiment gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916 is registered PAUSED with SETUP_BLOCKED, not queued/running. No TPU assigned, no staging/credential transfer, no model training or cloud-storage writes.

Blockers: no verified available compatible east5 v6e-8; remote runtime staging and observer integration not completed; durable full-state transport implemented and CPU-fixture validated, but not yet integrated or live-region validated; exact-topology full-model smoke, memory fit, and generated diagnostics not validated. Existing PostTraining9.8k recovery adapter does not support this Gemma4 MaxText recipe and must not be presented as its recovery path.

Automatic availability verification only: gemma-cot6144-availability.timer, every5min after prior check. It reads recorded identity/ownership and performs at most one bounded trusted-worker verification if a fresh READY/unreserved candidate exists. It never allocates, stages, launches, stops, or changes claims. Status in gemma/availability.json. This is explicitly NOT automatic launch or training recovery.

User authorization for Gemma synthetic-CoT6144 remains valid. Continue adapter integration and exact-topology smoke when capacity is usable; do not request the same model/dataset/length approval again. Do not launch Qwen.

## Storage plan

Current datasets, tokenizer assets, tests and fine-grained logs remain local. Training will require deterministic same-region durable full-state checkpoints plus a controller-local recovery index; no recurring GCS or gcsfuse listings. Publication cadence and full-state proof remain blockers, so there are no new training checkpoint writes yet.

## 2026-09-17 checkpoint transport progress

`gemma/regional_checkpoint.py` now implements immutable per-file publication, commit-last manifests, and hash/generation-pinned restore with full optimizer/data-state and locality checks. Eleven fake-bucket failure/regression tests passed. The native Tunix CPU checkpoint round-trip also passed: identical model/Adam state and identical next optimizer update after transport/restore. Evidence: `gemma/checkpoint-transport-validation.json`; isolated dependency lock: `gemma/checkpoint-test-requirements.txt`. No cloud checkpoint writes or TPU launches were performed.

Remaining: tracked-worker/controller integration and receipt indexing, pinned runtime staging, observer registration, authenticated W&B, exact-topology full-model smoke/text diagnostics, and real same-region publication/download/fresh-process restore. The availability timer remains verification-only.

## 2026-09-17 tracked-worker integration

The gated smoke now publishes its closed full-state checkpoint and records an atomic worker-local recovery receipt. A step-one restore smoke requires that exact receipt and uses a separate destination. Seven targeted lifecycle tests pass. Tracked checkpoint phases and original optimizer-step timestamps are preserved. No TPU launch or live cloud publication has occurred. Remaining integration: controller-side receipt collection/indexing, remote staging, board observer registration, and live exact-topology smoke/restore validation.

## 2026-09-17 controller receipt support

`controller_receipts.py` verifies exact run/worker/TPU identity, recipe/data hashes and a committed manifest before advancing a controller-local recovery index. `collect_receipt.py` performs bounded strict-trust reads from the exact active claim and physical node, using registered worker-0 status/receipt paths. Five ingestion tests, four physical-identity tests, and an actual local tracked-wrapper identity/progress fixture passed. Repeated receipts preserve their original evidence timestamps; failed workers may still contribute valid durable checkpoints without being declared healthy.

The collector is implemented but not scheduled for SFT because no SFT attempt exists. Remaining launch work: pinned runtime staging, board observer registration, attempt/collector wiring, and live exact-topology smoke plus fresh-process regional recovery validation.

## 2026-10-09: local runtime venv deleted (user request, disk cleanup)
`sft-runtime-venv` (7.1 GB) was deleted at the user's request to free space on the controller disk, which was 94–99% full. No process was using it. It is still referenced as `local_runtime.venv` in `gemma/launch-recovery-path.json` and `runtime_venv` in `gemma/runtime-build-plan.json`. Before any launch or recovery that uses it, rebuild it from `gemma/runtime-build-plan.json` (Python 3.12.14, uv 0.12.15, 371 packages) and check it against `gemma/runtime-installed-provenance.json`.

## 2026-10-12 correction: this SFT did run and complete
The sections above are stale. The run completed 233 updates on v6e-16: step 1 in us-central1-b (`gemma/central-v6e16/`),
steps 2-233 in europe-west4-a (`gemma/europe-v6e16-production/`, W&B gemma4-cot6144-europe-v6e16-production-20260918-r1).
Budget, tokens, evals: `/home/rebecca/gsm8k-budget-metrics-20261012/BUDGET.md` and `backfill/sft-cot6144.json`.
