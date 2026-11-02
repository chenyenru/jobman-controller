# Gemma synthetic-CoT SFT recovery adapter

`regional_checkpoint.py` implements checkpoint transport for the existing Gemma4 6144-token recipe. It does not launch training. Public entry points are `publish(root, step, recipe_hash, data_hash)` and `restore(receipt, destination, recipe_hash, data_hash)`; the `_to`/`_from` transport cores are dependency seams for local fixture tests and must not be called by operational launchers without the regional gate.

Publication requires worker-local storage, native Orbax model and optimizer metadata, a positive optimizer step, the matching recipe/data hashes, and consumed-microbatch state. Worker region comes from authenticated compute metadata. Only the single-region `rebecca_east5` bucket is accepted. Objects use deterministic per-step paths under `afterpretraining/gsm8k-synthetic-cot6144/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916/`.

Each native checkpoint file is uploaded with a create-only precondition and checksum validation. The immutable `COMMITTED.json` manifest is published only after every file verifies. Interrupted publication may reuse identical existing objects. A conflicting object fails closed. The returned receipt pins the manifest SHA-256 and step; preserve it in a controller-local recovery index before retiring an attempt.

Restore reads only the exact manifest and listed object generations, checks all hashes and recovery metadata, and writes to a new worker-local destination. Incomplete downloads are kept under `.restore-incomplete` for inspection and are never treated as usable checkpoints. Existing restore destinations are never intentionally overwritten. The operational caller must retain its exclusive attempt/restore lock throughout restore and subsequent launch.

Class A pattern: one conditional create per native checkpoint file, then one immutable commit object. Retries use direct metadata reads, not bucket listings. No logs, heartbeats, or raw synthetic responses are uploaded. Publication cadence for production remains unset until exact-topology smoke and recovery validation establish a useful preemption/recomputation tradeoff; do not publish every training step merely because smoke saves step one.

Validation: `test_regional_checkpoint.py` covers round-trip bytes, interrupted publication and reuse, immutable conflicts, model-only rejection, mismatched recipe/data progress, manifest hash and path traversal, changed object generations, pre-existing destinations, symlinks/nonlocal filesystem scans, and worker/bucket regionality. These are fake-bucket tests with no cloud writes. `check_checkpoint_transport.py` tests an actual native Tunix checkpoint through the same fake-bucket transport, then compares model/Adam state and the next optimizer update. Its separate JSON result records whether that test passed.

Remaining operational gates: wire transport and receipt indexing into tracked worker/controller lifecycle; stage pinned runtime on an exclusively owned compatible worker; register deterministic log/status paths with the board observer; validate authenticated W&B; execute exact-topology full-model update/text diagnostics and fresh-process full-state restore; verify a real same-region publication/download/restore before production. The existing availability timer still performs verification only.

## Worker integration (2026-09-17)

`checkpoint_lifecycle.py` is wired into `run_train.py`: after the native save is closed, it publishes the checkpoint and atomically records the exact durable receipt in worker-local `checkpoint-index.json`. Publication failure does not produce a successful smoke result. The tracked wrapper passes run/worker identity to the child and distinguishes checkpoint phases from optimizer progress. Repeated log lines and heartbeats do not renew the optimizer-step timestamp.

The step-one restore smoke requires `COT_EXPECTED_RESTORE_STEP=1` and a staged exact `COT_RESTORE_RECEIPT`. Its launcher uses a separate local output subtree and W&B run ID; it never overwrites the initial smoke checkpoint. Transport download precedes native trainer restore, which still checks model/optimizer and deterministic data-position state. Production remains explicitly gated.

Seven lifecycle tests verify failure handling, indexing, receipt matching, local path/worker constraints, progress timestamp stability, and actual training-hook save-close-publish order. Five monitor tests cover deduplication and identity-matched measured progress. Remote staging, board observer integration, controller receipt ingestion, live same-region recovery validation, and full-model TPU smoke are still pending.

## Controller receipt collection (2026-09-17)

`collect_receipt.py --attempt <saved-attempt.json>` reads only `worker-0.status.json` and `checkpoint-index.json` from the exact claimed worker using existing strict SSH trust. The attempt must pin resource ID, full assignment identity, run ID, physical Cloud TPU node ID, and creation time. Replaced nodes, changed topology, missing trust, and lost claims fail closed. No access is bootstrapped by the collector.

`controller_receipts.py` validates capture identity, recipe/data hashes, and the exact committed manifest before atomically advancing controller-local `controller-checkpoint-index.json`. Repeated captures do not renew timestamps; lower steps or conflicting same-step commits are rejected. Checkpoints may be preserved after a worker failure without declaring the attempt healthy. This index does not assert a successful native restore or authorize claim retirement. Five controller validation tests and four physical-identity tests pass.

Remote collector execution is not enabled until the launch adapter writes the saved attempt and registers these deterministic paths. No SFT worker currently exists. Remaining work is pinned runtime staging, board adapter registration, launch/controller wiring, and live exact-topology update/text/restore validation.
