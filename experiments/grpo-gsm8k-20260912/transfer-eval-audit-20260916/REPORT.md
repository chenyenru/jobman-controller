# Gemma GRPO transfer and evaluation audit — 2026-09-16

Scope: exact installed JAX/Tunix source from failed v6e-32 worker0; the current
GRPO guard and launch recipe; the shared vLLM evaluation worker/controller;
all 500 saved Gemma base and 500 saved Gemma SFT MATH completions. This is not
an exhaustive audit of the separate Qwen/Europe evaluator or every TPU kernel.
No training restart, evaluation launch, official score replacement, or live
runtime modification was made by this audit.

## Confirmed transfer failure and tested candidate

JAX 0.11.0 `dispatch._different_device_order_reshard` constructs `new_s` with
**target** memory kind, then calls `xc.reorder_shards(..., REUSE_INPUT)` on the
**source** buffers. Changing both device order and pinned_host→device memory
therefore relabels host buffers as device buffers before moving them. The exact
error reproduces on four CPU devices using the deployed JAX version; this is
not a speculative TPU OOM explanation.

Candidate: `../memory_kind_transfer.py` wraps a reshard function. First perform
an actual memory-kind transfer with the source partition and device order;
then invoke the original reshard to the destination mesh. For distributed
arrays, move addressable shards locally and reconstruct the same global array
in the order of `addressable_devices_indices_map`. Wait for completion before
releasing intermediates. Do not gather the whole model onto one controller,
relabel buffers, or disable offloading to conceal the bug.

Integration point: pass `wrap_reshard(reshard.reshard_pytree)` as `reshard_fn`
to this Gemma sampler's `transfer_state_directly` call, retaining the existing
chunk size. Limit this to the workload's direct-sync path; globally wrapping
all Tunix reshard calls could stage an entire model outside the chunk boundary.
Revalidate/stage the changed recipe before another tracked attempt. The helper
is prepared locally and has not been installed in the failed TPU runtime.

Validation:
- `transfer-tests.log`: 10 passing tests, including the unpatched failure,
  sharded/replicated layouts, FP32/integer/extended PRNG types, source survival,
  reverse transfer, and the actual copied Tunix reshard function with NNX state.
- `multihost-rank{0,1}.log`: two real JAX CPU processes, two local devices each,
  non-fully-addressable arrays, reversed cross-process device order, exact
  shard-value equality, and correct destination memory kind.
- Still unverified: eight-host TPU behavior, full-model peak HBM, rollout/actor
  numerical parity, generation/reward correctness and an optimizer update.

## Confirmed evaluation defect: extraction poisoned by echoed instruction

The parser configuration returns `[42]` for `The answer is $\boxed{42}$.`
but returns `[]` after appending the instruction containing an empty
`\boxed{}`. The actual configured Math-Verify 0.9.0 and dependencies match the
saved manifest. The evaluator scores all decoded completion text, including
fabricated subsequent turns; `skip_special_tokens=True` hides the new-turn
marker in the human-readable text but the marker remains in saved token IDs.

Saved Gemma base data:
- 249/500 completions contain generated `<|turn>` token105.
- 372/500 echo the exact reasoning/empty-box instruction.
- 363/500 have recorded extraction failure; 204/500 are truncated.
- 134/500 repeat an identical nontrivial line at least five times.

Diagnostic sensitivity check, restricted to the 348 failed extractions that
contain the exact echoed instruction: removing only that instruction recovers
336 extractions, including 161 answers matching the reference. Manual examples
0, 11, 13, 14, 26 and 27 contain an actual correct boxed answer before the
fabricated user turn. These counts are **not an approved replacement score**:
the diagnostic modifies the extraction input and does not resolve every
multi-answer/turn-boundary case. Official saved scores remain unchanged.

Required repair: define and version one completion/turn-boundary policy and
one nonempty-answer extraction policy; unit-test empty boxes, multiple answers,
role tokens, EOS, truncation, and contradictory `boxed`/`####` answers. Preserve
raw token IDs. Apply the same protocol to base and SFT and publish separate
rescored results. Adding token105 as a generation stop would itself change
the generation protocol and requires a separately disclosed rerun.

The base/SFT score gap cannot currently be read as a clean capability gain.
This does not prove a remaining vLLM kernel fault: base-model chat behavior,
backend fidelity, and completion/scoring policy need separate checks.

## Confirmed validation gaps in weight transfer

1. **Incomplete coverage.** `validate_direct_sync_layer_coverage` checks only
   paths containing `layers_N`. A synthetic source missing embedding and final
   normalization passes. Current log's “655 parameters” therefore proves layer
   coverage only. Require every destination parameter, including embeddings,
   final norm and output projection/tied weights, to be accounted for.
2. **Permissive shape repair.** `_align_per_axis` repeats any non-MoE tensor
   dimension that is an integer multiple. The actual function accepts a bogus
   embedding shape mismatch and transforms `[2,3]` into `[2,2,3,3]`. Require
   exact shape/dtype by default, with an explicit allowlist for validated KV-head
   expansion and MoE padding/fusion. `sync-guard-audit.json` reproduces both gaps;
   neither reproduction proves that the live checkpoint's corresponding leaf
   was wrong.
3. **MoE numerical/layout and memory risk.** Live logs show split widths
   704+704 fused into padded width2048 at TP2/EP16. Padding can be legitimate,
   but structural coverage does not prove correct interleaving or expert order.
   Fusion/alignment processes the full tree before `_reshard_in_chunks`, so
   chunking does not bound all preprocessing allocations. Compare sentinel
   tensors and logits against the native checkpoint loader and measure memory.
4. **Host optimizer loop contract.** The independent v6e-8 attempt failed at
   `train_step.func.jitted_fn._cache_size()` because its adapter returns a plain
   function. Existing numerical-only tests missed the real training-loop entry.
   This remains a separate confirmed defect; it does not affect the v6e-32
   profile's ordinary sharded optimizer.

## Evaluation smoke and provenance gaps

The automatic smoke rejects long repeated characters but accepts repeated
sentences/new conversation turns and requires only one extracted answer. The
base run's first four already contain two extraction failures and two token-
limit completions. Score/accuracy must not become a selection gate, but such
structural anomalies should require diagnostic review before benchmark release.

The replacement manifests hash `scoring_worker.py`, while their controller
actually scores inline in `controller.py`. They hash MaxEngine but omit the
actual vLLM adapter/TPU inference sources; an OfflineEngine KV-cache source hash
is inherited into the replacement manifest. These are reproducibility gaps,
not proof that a score was altered. Record the effective scoring code and
actual runtime files, rather than unused or inherited hashes.

Checks that passed on all 1,000 saved Gemma rows: manifest hash, complete unique
indices, per-row protocol hash, exact rendered-prompt hash, question/reference
alignment with the frozen dataset, tokenizer hash, completion-only lengths,
absence of configured stop IDs inside completions, length-limit accounting,
and summary recount. Prefix-cache invalidation and KV-cache recreation also
exist in the current GRPO update path. No prompt slicing or row-misalignment
bug was found in these checks.

## Next validation sequence

1. Integrate the memory-kind workaround at the chunked direct-sync boundary.
2. Add full parameter coverage and explicit supported shape transformations.
3. Validate initial and post-update actor/rollout logits and raw generated tokens
   on fixed prompts at the intended topology; inspect reward behavior.
4. Complete one full GRPO update with measured HBM/host memory before production.
5. Repair and version evaluation turn/extraction handling, then consistently
   rescore base/SFT saved outputs and distinguish those from future reruns.

Evidence files in this directory preserve the exact source snapshots, test
logs, synthetic reproductions, corpus audit and extraction sensitivity results.
JAX memory-kind semantics: https://docs.jax.dev/en/latest/notebooks/host-offloading.html
