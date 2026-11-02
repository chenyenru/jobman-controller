# Review 2 (correctness evidence) - Fable + Codex, 2026-10-12 ~11:55 UTC. Verdict (both): Stage 1 NOT ready.

Accepted findings -> actions:
1. Reference not fp32 (config.param_dtype bf16 casts vision/deepstack at model.py:1479; pixels built bf16 in
   runner._global_actor_model_inputs; Splash vision kernel precision unknown) -> correctness2: param_dtype=f32 on every
   ModelConfig, f32 pixels, dense f32 vision attention replacing Splash, highest precision, dtype audit via hooks.
2. Gradients not on-policy for bf16 variants; clipping share unmeasured; positive advantages only; cosine not measured
   -> ratio-1 runs (old = each config's own logps) + realistic runs (old = sampler logps); log clip fractions, norms,
   measured cosine; mixed-sign advantages.
3. C3 inferred -> direct gradient and logp comparisons bucket vs bucket+1024 and mb2 vs mb1.
4. RESULTS overstated; C1 aggregation undefined -> report every row; C1 rule: per-row mean <= 0.005 for every row,
   except rows proven hypersensitive (C5 procedure) - to be confirmed with the user.
5. C5 hypothesis only -> independent HF PyTorch fp32 forward on worker 1 CPU for the exact rank-4 row; inspect
   top-2 logits at flipped positions.
6. C7 thin (merge hosts only 4; prefix dilution; 1024 tokens; truncation counter) -> group-check v2: post-merge-only
   stats, permuted-batch control (no merge), 4096 tokens, fixed counter.
7. Synthetic completions -> real sampled completions from the production sampler (also yields C4 behaviour logps).
8. Evidence on superseded revision -> rerun on current code (dev-opt3 = branch 6bd23eb + nothing else); record hashes.
9. mb2-check RESULTS "fp32 reference" label for bench_mb2_fp32 is wrong (DEFAULT precision, bf16 vision) -> relabel.
