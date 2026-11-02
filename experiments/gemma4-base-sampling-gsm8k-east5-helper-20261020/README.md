# us-east5 helper: base-model GSM8K T=1 behavior sampling · 2026-10-20

User: "let them help with base T=1 sampling". The idle us-east5 v6e-64 / v6e-32 are board-assigned to the KL-off RL-Zero runs.
This helper samples the remaining questions of `gemma4-base-sampling-gsm8k-euw4-20261016` on them.
- Experiment `gemma4-base-sampling-gsm8k-east5-helper-20261020` (board ACTIVE, no assigned slices), unit `…-east5-helper-20261020.service`.
- Protocol `manifest/protocol-v1.json` (`24b1bb680963…`), derived from the Europe run's v1. Prompts, data, decoding, scoring,
  per-token arrays, engine, subset file and `behavior_sampling.py` are identical (preflight asserts this). Only these differ:
  - checkpoint: the us-east5 copy of the same base weights (the one the original 200-question run used);
  - bucket: `rebecca_east5`;
  - worker: name, region and bucket only.
- Placement: v6e-64 as 16 single-host workers (validated by the us-east5 sampling run, 2026-10-15) or v6e-32 as 8 single-host workers
  (unvalidated: canary first, disabled on a failure before its first shard). Each worker uses ep2 x tp2, decode batch 4.
- Lending: launches only while BOTH KL-off runs are placed on other slices. It stops (completed shards kept) as soon as either needs
  the slice (`yield_slot`, reading their controller-state.json).
- Coordination: `/home/rebecca/base_sampling_coord.py`. Each site skips questions the other completed or leases. Europe works up
  from position 0 and this helper works down from 1118. Completion means the two sites' completed questions cover all 1,119.
  The Europe controller got the same check (backup `controller.py.before-coord`).
- Preflight 4/4. At registration (~04:30 UTC) Europe had 454/1,119. The v6e-64 and v6e-32 were preempted minutes later;
  the helper waits for their replacements.
- 2026-10-20 ~04:10 UTC (user: "let the helper use the v6e-8 too"): `PLACEMENTS` += v6e-8 (us-east5-b, single host, ep4 x tp2, decode batch 8:
  the v6e-8 layout validated by the us-east5 sampling run). The idle v6e-8 (`olmo3-v6e8-retry4-east5b-20260826:2`) belongs to the completed
  behavior-sampling experiment, so no active experiment holds it. The protocol manifest is unchanged (samples do not depend on topology). Backup
  `controller.py.before-v6e8`; controller restarted (code = disk). Staging on the v6e-32 restarts with it.

- 2026-10-21 00:50 UTC (user: "move this [PostTraining9.8k eval] to the v6e-8s i have in us-east5" / "Stop helper, eval now"): the
  session on us-east5 v6e-8 machine-7 (1d0b372f4e21448c) was yielded by hand. The controller was stopped, the worker was marked
  `yielding` with its assignment released (question 936 returned to the pool), the unit was stopped (chips idle), and the controller
  was restarted; it closed the claim (LOST). machine-7 and the other us-east5 v6e-8 slots now belong to the eval
  (`/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/assign_east5_v6e8_20261021.py`). The helper does not use slots that
  another active experiment holds. State backup: `state.before-yield-machine7-to-eval-20261021.json`.
- 2026-10-21 01:29 UTC (user: "both, give it to the helper for now"): the eval's idle v6e-32 `us-east5-b-v6e32-three-20261020:0` was lent
  to this helper. The eval's v6e-32 layout had hit OOM at engine init at 01:18 and was disabled. The board and the central reservation now
  name this helper (`/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/lend_v6e32_three0_to_helper_20261021.py`). The helper claimed it at
  01:30:23 with all hosts proven idle and launched its 8 single-host parts. It goes back to the eval once the eval's v6e-32 fix is
  ready and the user agrees.
