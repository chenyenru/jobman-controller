# Base-model GSM8K behavior sampling, remaining 1,119 questions · europe-west4-a · 2026-10-16

User: "on europe-west4-a, try to finish the rest of the full gsm8k eval for the base model" → chose "Base T=1 sampling, all GSM8K".
(The base greedy GSM8K eval was already complete: 148/1,319.)

- Experiment `gemma4-base-sampling-gsm8k-euw4-20261016` (board ACTIVE, `register.py`; resource `europe-west4-a-v6e8-extra2-20260913:1`
  assigned), unit `gemma4-base-sampling-gsm8k-euw4-20261016.service` (enabled), W&B project `gemma4-behavior-sampling`.
- Protocol: `manifest/protocol-v1.json` (`ac0893d8917f54d8…`), derived from the us-east5 sampling run's v6 manifest. Changes:
  1. Questions: the 1,119 GSM8K test indices outside its 200-question subset (`manifest/subset.json`). Together the two runs cover all 1,319.
  2. Checkpoint: base only, the europe-west4 copy (`base-maxtext-24548b62-eager-west4-v1/0/items`, eager format; restore with
     ocdbt/zarr3 off). This is the copy the base greedy eval used.
  3. Dataset: GSM8K std prompt only.
  4. Placement: v6e-8 in europe-west4-a only.
  5. Storage: `rebecca_europe_west4`.

  Unchanged: prompts, seeds 0–7, sampling key (seed, 100000+index, position), T=1 full softmax, 6,144 tokens, stops, scoring,
  per-token arrays, and `behavior_sampling.py` (byte-identical). The worker differs only in name, region and subset-size assertion.
- Region: the runtime is restored on the host from the Europe bundle (`runtime-bundle.json`, `restore_runtime.py`). The checkpoint and
  shards stay in europe-west4. The us-east5 controller sends only control traffic and small worker files over SSH.
  Reading the shards on this VM for the report would be a cross-region read and needs user approval.
- Preflight `pytest test_preflight.py` 4/4. Controller code e68ffd35039f.
- 2026-10-18 (user: "for europe-west4-a, yes, use the second europe-west4-a v6e-8"): `europe-west4-v6e8-extra-20260914:0` assigned
  (`../grpo-gsm8k-20260912/rlzero-beta0-fp32-20261016/reassign_20261018.py`); `MAX_PLACEMENTS={'v6e-8':2}`; controller restarted
  (backup `controller.py.before-2xv6e8`). Status at the change: 278/1,119 questions; 31 worker launches so far (frequent spot preemption).
- 2026-10-20 (user: "let them help with base T=1 sampling"): us-east5 helper `../gemma4-base-sampling-gsm8k-east5-helper-20261020` on
  slices lent by the KL-off runs. Question coordination via `/home/rebecca/base_sampling_coord.py`: this run skips the helper's completed and
  leased positions, and completion is checked across both sites. Backup `controller.py.before-coord`; controller restarted
  (code d5780c26cf6b = disk). Europe at the change: 454/1,119.

- 2026-10-21 (user: "delete the suspended v6e-8 in europe-west4-a and replace them with my requests. use them to run base model
  sampling"; choices: 7 new spot v6e-8, all used concurrently).
  - 7 new slots `europe-west4-a-v6e8-seven-20261021:0-6` are assigned here on the board and in the central reservations.
  - `MAX_PLACEMENTS` for v6e-8 went from 2 to 9 (backup `controller.py.before-9xv6e8`). The preflight passes 4/4, and
    the unit was restarted with code_sha c7285593… = disk.
  - The new requests are quota-blocked (europe-west4 spot v6e) until quota frees. linrong's 7 suspended requests were
    not deleted (permission denied; that's up to the user).
  - At 19:24 UTC the run's own v6e-8 was preempted, at 626/1119 questions.

- 2026-10-22 06:56 UTC: **complete.** Both sites together cover all 1,119 questions (this run 739, us-east5 helper 380), and
  both controllers exited 0.
- 2026-10-22 (user: "fix the combined summary"): `base_sampling_coord.write_combined` counted each result ref once per
  question it covered, so a ref covering k questions had its rows counted k times. That inflated the combined samples
  (14,840), correct (916), truncated and extraction-failure counts. pass@8 was unaffected (repeated samples don't change
  any()).
  - Fixed to iterate each winning ref once (backup `base_sampling_coord.py.before-combined-fix-20261022`) and recomputed.
  - `results/combined/combined-summary.json`: 1,119 questions × 8 = 8,952 samples, 551 correct (6.16% per sample),
    pass@8 37.27%, 2,048 truncated, 108 extraction failures.
  - Independently checked against the 751 refs, at 8 samples per question. Per-site summaries were already correct.
  - The old file is kept as `combined-summary.before-fix-20261022.json`.
