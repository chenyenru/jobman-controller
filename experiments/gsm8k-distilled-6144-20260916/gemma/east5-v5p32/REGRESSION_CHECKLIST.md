# SFT east5 v5p-32 regression checklist
- [x] Four workers, 16 JAX devices; FSDP16, per-device batch2, accumulation1, global batch32, 233 updates, context6144.
- [x] Preserve dataset revision/hash, completion-only loss, full shuffle and seed42.
- [x] Dtype comparison uses numpy canonical names (previous config preflight failure).
- [x] 11 transport tests: wrong region/topology, stale trust, duplicate/fenced claim rejected.
- [x] Three configuration/locality checks passed.
- [x] Device VFIO ownership checked on all four workers; transient unknown Python processes exited before clean recheck.
- [x] Four pinned runtime installations completed and prior SFT claims LOST.
- [ ] Fully resolved MaxText config and exact TPU topology pass.
- [ ] Native full-model forward/backward and optimizer update; loss finite.
- [ ] Generated text/tokenization correctness and full-state checkpoint durability/restore pass before production.
- [ ] Prior GRPO failures (garbled generation, reward extraction failure, memory peak) cannot be treated as fixed by SFT setup.

Bounded executable smoke path (after staging): `/home/rebecca/.venvs/jobman-v4/bin/python /home/rebecca/gsm8k-distilled-6144-20260916/gemma/east5-v5p32/start_when_ready.py`.
This executes preflight and a single fenced smoke dispatch, not merely a timer. Production stays gated. Scheduled monitor remains paused.

Capacity failure: Cloud PREEMPTED at 08:46:01 UTC after all four setups and payload staging. Config preflight refused exact-node health before constructing a trainer. Saved `node-after-preflight-failure.json`; corrected bounded-launch failure classification. No unchanged training configuration was retried.
