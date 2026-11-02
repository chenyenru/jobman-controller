# Authorized Gemma smoke on east5 v5p capacity

One logical experiment: `gemma4-base-grpo-v6e32-auto-smoke-20260916`.
The user authorized both Rebecca v5p candidates on 2026-09-17. The controller prefers v5p-64, then v5p-32, with no second active placement or standby reservation.

- v5p-64 slot: `east5-v5p64-extra-20260915:0`, 8 workers / 32 JAX devices, actor FSDP16 TP2, rollout EP16 TP2, train microbatch 2 prompts (16 expanded sequences).
- v5p-32 slot: `east5-v5p32-extra-20260915:0`, 4 workers / 16 JAX devices, actor FSDP8 TP2, rollout EP8 TP2, train microbatch 1 prompt (8 expanded sequences).
- Base checkpoint step zero, revision `24548b62aa021d562695c04aaf7758a1ea47990b`, existing committed checkpoint in `rebecca_east5`; no cross-region copies.
- One update only, batch32/G8, 256 prompt tokens plus1024 generated, same reward and parity checks. Actor/reference pinned-host offload; device-resident optimizer and vLLM weights.
- Fully resolved shell/config validation, pinned mesh contract, adapter scope tests and 11 focused recovery tests per target passed. A live TPU smoke pass remains unverified until generation, reward, reference scoring, backward/update, before/after parity and actual text/reward review complete.

Automatic service: `gemma-v6e32-smoke-auto.service`, 5-minute timer, entry `auto_gemma_east5_v5p.py`.
Authoritative live phase: `/home/rebecca/.local/state/gemma-v6e32-smoke-auto/status.json`.
Worker log/status and audit paths are registered through the narrow workload adapters under each topology directory.
The recovery path preserves exclusive claims and staging, never repeats ambiguous dispatch, and stops after a worker failure or an observed update. Capacity-loss restart requires exact old TPU absence and LOST claim fencing. Production is never launched by this service.
