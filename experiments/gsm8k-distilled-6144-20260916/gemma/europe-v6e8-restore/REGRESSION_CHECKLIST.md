# SFT central v6e-16 validation
- [x] 4 workers, 16 JAX devices, FSDP16, batch2/device, accumulation1 = global batch32.
- [x] Preserve 233 updates, sequence6144, model/data revisions and completion-only loss.
- [x] 11 transport regressions passed: claims, fencing, identity, health, topology, locality.
- [x] 3 configuration/locality tests passed; negative locality fixture corrected to east5 for central target.
- [x] Dtype canonicalization retained from previous failed config smoke.
- [x] All-worker idleness and exclusive claim before staging.
- [ ] Fully resolved config on exact topology; pinned runtime and W&B auth verified.
- [ ] TPU forward/backward optimizer smoke and finite loss.
- [ ] Generated-text correctness and durable full-state restore before production.
- [ ] Production completed233 steps.

Bounded executable path: `/home/rebecca/.venvs/jobman-v4/bin/python /home/rebecca/gsm8k-distilled-6144-20260916/gemma/central-v6e16/start_selected.py`.
No repeating uncertain dispatch; check saved attempt receipts. Periodic monitor remains paused.

- [x] Fixed demonstrated MaxTextConfig optional-field AttributeError in both config validator and trainer guard. Missing/None accepted, active dynamic microbatching rejected; batch/schedule unchanged. Regression passed with pinned NumPy/ml_dtypes.
- [x] All4 failed r2 workers exited before patch; old source preserved, hashes compared, payload manifests resealed; r3 preflight is one fenced repair retry.

- [x] r3 passed config checks/topology then failed receipt serialization: ReorderStrategy enum not JSON-serializable. r4 records json.loads of the existing canonical hash bytes, preserving identical config digest and full values. No training changes.

- [x] Optional MaxText microbatch attribute: absent/None accepted; configured dynamic microbatch rejected.
- [x] Canonical enum-valued resolved configuration survives JSON receipt serialization with matching hash.
- [x] Cloud worker index is not JAX rank: accept rank permutations, reject duplicate/missing workers, record both identities. Local regression passed; patched trainer staged 4/4.
- [ ] Exact-topology repaired smoke r2, text correctness, and fresh-process durable restore.

- [x] r2 failed before first update because MaxText maps accumulation=1 to Tunix None. Use get_with_default, preserve original representation; None/1 pass and 2 fails local regression. Failed services stopped 4/4; no progress discarded.

- [x] r3 all-worker compile OOM: 31.27G required /31.24G HBM,32.33M excess. Remove unnecessary full-gradient MultiSteps buffer when k=1; clipped AdamW three-step numerical regression passes. Preserve batch32, sequence6144,233updates; no previous optimizer checkpoint exists.
- [ ] r4 exact-topology memory smoke and full-state checkpoint restore.

- [x] r4 HLO temp OOM31.96G/31.24G; pinned Tunix JIT omitted model donation. Guarded AST patch adds model donation without changing recipe. NNX numerical regression passed3steps, updated model usable. Staged4/4, r5 preflight4/4 and dispatch4/4.
- [ ] Verify r5 TPU memory fit/update; local numeric test is not a TPU smoke.

- [x] r5 guard rejected AST hashes across Python versions. Hash exact normalized method source instead; worker and local runtime sources byte-match. Preserve exact donation contract and fail closed on source changes.

- [x] R6 memory failure persisted32.51G/31.24G despite donation. All failed services verified terminal and PIDs absent before staging. R7 uses per-device1 x16devices x2accumulation=32. HF Tunix loader yields4examples/worker/microbatch; two microbatches per optimizer update. Accumulation regression passed: no first-microbatch update, second equals clipped mean-gradient AdamW. Preserve sequence6144 and233updates.
- [ ] R7 exact-topology TPU smoke, text validation, durable checkpoint and full-state restore remain required.

- [x] r7 completed update1 and full model+optimizer committed checkpoint1. Memory fit verified at microbatch1/accumulation2.
- [x] Progress hook accepts one-based buffered metric step<=actual trainer counter; no duplicate timestamp refresh. Local regression passed.
- [x] Finalization no longer saves after trainer closes checkpoint manager; receipt metadata checks2microbatches/update.
- [x] Step1 receipt binds committed native metadata, model+optimizer item metadata, recipe/data hashes and us-central1 locality. Restore command uses original checkpoint namespace rather than a new empty directory.
- [ ] Fresh-process restore1→2 and generated-text review remain unverified.

- [x] Restore preflight rejected checkpoint_dir mismatch4/4 before launch. Correct quoted run_name override to original r7 checkpoint namespace; keep separate W&B restore ID. Static resolved-argv regression passes; preflight v2 pending.

- [x] Restore checkpoint_dir trailing slash canonicalization: equivalent URI accepted, other checkpoint rejected; committed receipt hash verified in regression. Normalize publish/verify URIs while preserving exact bucket/prefix. Staged4/4.

- [x] Fresh-process full-state restore1 followed by optimizer2, four workers exit0; durable checkpoint2 independently verified.
- [x] Production entry rejects step-zero, absent/incomplete validation artifacts (local checks only).
- [ ] Production generated-text gate remains unsatisfied. Original node deleted before production staging. Preserve step2; step1 recovery script is obsolete.

Europe parallel test: 1 worker,8 devices,FSDP8,per-device1,accumulation4; source step1 and32 consumed examples. Preserve original full state; separate output namespace; no step-zero training. CPU topology mapping pending; exact TPU restore/compile/update pending. No generation/reward/reference-scoring stages in SFT; text diagnostic still required.

- [x] CPU source/destination HF shuffle+partition check: same32 consumed examples and same next global batch.
- [x] CPU Optax transition k2→k4 preserves moments and schedule; next mean-gradient update matches reference.
- [x] Exact Europe worker platform ownership,8 devices, exclusive parallel claim.
- [x] Pinned runtime installed; payload sealed; observer validates correct identity and rejects wrong node.
- [ ] Europe HF import all312 files and120439852908bytes verified.
- [ ] Fully resolved TPU config and W&B authentication preflight.
- [ ] Native full model+optimizer restore from step1, compilation and optimizer2.
- [ ] Generated-text diagnostic and fresh-process target-checkpoint recovery; production remains disabled.

- [x] Empty CLI override must contain literal double quotes: YAML parses load_parameters_path= as None. r2 uses load_parameters_path="" and passes the parsing regression. Original failed logs and payload preserved.

- Direct training failed TPU mmap with systemd LimitMEMLOCK=8388608, while SSH login limit is unlimited. Set only training unit LimitMEMLOCK=infinity; preserve recipe and failed logs.

- TPU initialization also requires service LimitNOFILE soft limit above default1024. Observed fatal eventfd exhaustion; set LimitNOFILE=1048576 together with LimitMEMLOCK=infinity. No model/config recipe changed.
