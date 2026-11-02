Review request (read-only; do not modify files or run anything on a TPU or the network; this VM has 15 GB RAM).

Context: deciding whether Stage 1 (correctness gate) of /home/rebecca/geo3k-8b-v3-v5p64-20261011/analysis/GOAL.md passes.
Your previous review (analysis/reviews/review2-*.{md,log}) said it did not; the response plan is
analysis/reviews/review2-resolution-plan.md. C1 was revised with the user (relative to the mb1 + f32-logits baseline;
see GOAL.md). New evidence, all under /home/rebecca/geo3k-8b-v3-v5p64-20261011/analysis/:
- correctness2/ (bench_correctness2.py, bench-*.log, rows-rank*.json, RESULTS.md): real sampled completions,
  dtype-audited fp32 reference, ratio-1 and sampler-old gradients with measured cosine and clip fractions, direct
  mb2-vs-mb1 and bucket comparisons; hf_check.py + HF results (independent fp32); synth/ (HF fp32 and bf16 on the
  synthetic outlier row).
- group-check2/ (bench_group_check2.py, bench-*.log, RESULTS.md): grouped decode, post-merge stats, permuted control.
- nonfinite-off/RESULTS.md (C4 ratios, C8), cpu-suite/RESULTS.md (C6), remat-bench/RESULTS.md.
Code under test: /home/rebecca/geo3k-8b-v3-v5p64-20261011/dev-opt3/source (= branch geo3k-v3-opt-20261012 @ 6bd23eb,
repo /home/rebecca/repo/qwen3vl-tpu-geo3k-v3-opt).

Questions: (1) Does each item C1-C8 now pass under the criteria in GOAL.md, given these measurements? Check the
benches for flaws (reference really fp32? correct alignment? comparisons at the right positions? global vs per-host
quantities?). (2) Are any conclusions in the RESULTS files overstated? (3) Is the pre-existing finding "bf16 gradient
cosine 0.69-0.87 to fp32 on one 16-row batch" being handled appropriately as non-blocking, or does it warrant action
before training resumes? (4) What, if anything, is still missing before the gate can pass?
Report concrete flaws first (file:line), then a pass/fail judgement per item. Be terse.
