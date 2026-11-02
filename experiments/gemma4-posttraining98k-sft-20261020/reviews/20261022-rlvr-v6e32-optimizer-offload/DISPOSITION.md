# Optimizer-offload round dispositions (2026-10-22, deployed 14:12, 14:48, 15:17 UTC)

All four reviews: "Blocking issues: no" (Codex x4, Fable x4 incl. follow-ups).

| Item | Disposition |
|---|---|
| Adam moments on pinned host during accumulation (v6e layouts) | Deployed 14:12. TPU evidence (A e6b46d4cfb20, B 7b480c0ba437): no OOM; each move frees 6.33 GB; B step 1 at 15:12:48 validated v6e-32 (fp db7345d4395e68a7, HBM peak 19.39/31.24 GiB); A step 46 at ~15:15 (cross-topology restore of 45 verified by progress). |
| Fable #3 recovery if train() ends without an update | First as a per-update_actor call (deployed 14:12): tunix calls update_actor per microbatch, so it round-tripped the optimizer every microbatch (3.4 s + 5.5 s of ~12.4 s). Follow-up 2 (15:17): recovery moved to RLEngine.sync_weights (end of each global step); reads between microbatches are scalar host reads only (CPU compile spy: none). |
| Fable #5 host RAM | move_optimizer budgets local shards against MemAvailable (80%), refuses loudly. |
| Changed layout lifts its own stale disable | controller.layouts_disabled; fingerprint-less records kept; sibling records only on matching fp. |
| No reference model at beta 0 (coordinating-session question) | Deployed 14:12: tunix computes reference log-probs only when beta != 0; RLCluster(reference=None). Saved init time and ~3.2 GiB/chip host RAM; it never held HBM at the update. Codex (None, REFERENCE) concern unreachable (Fable). |
| Rollout fast init did not engage (vLLM plugin class) | Deployed 14:48: install_rollout patches the installed plugin maxtext_vllm_adapter.adapter (required) and the namespace copy; idempotent; GRPO_FAST_INIT_ROLLOUT_HOOK. Engagement proof on the TPU: GRPO_FAST_INIT mode=rollout_sync zero_filled>0, then the first sync. |
| Codex follow-up 2 #2 comment said checkpoints save after sync | Fixed: saves are inside train() on the update microbatch, after the split step's move-back. |
