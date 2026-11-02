Review request (read-only; do not modify files or run anything on a TPU or the network; this VM has 15 GB RAM).

We are deciding whether a correctness gate passes before speed work continues on a Qwen3-VL-8B GRPO trainer (TPU
v5p-64, 8 hosts, JAX 0.9.2, bf16 compute with fp32 master weights). The gate and its criteria:
/home/rebecca/geo3k-8b-v3-v5p64-20261011/analysis/GOAL.md (Stage 1, C1-C8).

Evidence to scrutinize:
- analysis/correctness/RESULTS.md, bench_correctness.py and its logs bench-*.log (on-policy gradients/logps vs an
  fp32 reference).
- analysis/mb2-check/RESULTS.md and the benches there (bench_mb2_check.py, bench_mb2_diag.py, bench_mb2_fp32.py,
  bench_mb2_bisect.py, bench_mb2_ref.py, encode_diff.py; logs check-f32-*.log, ref-*.log, ref-f32-*.log,
  bisect-*.log, diag-*.log, fp32-*.log).
- analysis/group-check/RESULTS.md (grouped decode equivalence).
All paths are under /home/rebecca/geo3k-8b-v3-v5p64-20261011/. Code: /home/rebecca/geo3k-8b-v3-v5p64-20261011/dev-opt3/source.

Questions:
1. Does each conclusion (C1, C2, C3, C5, C7 and the claimed root cause of the micro-batch-2 error: bf16 LM-head logits,
   fixed by QWEN3VL_LOGITS_F32=1) follow from the measurements? Look for flaws in the benches themselves: is the fp32
   reference really fp32 everywhere (vision, attention kernels, logits, gradients)? Are behaviour logps aligned to the
   right tokens? Are rows compared at the right positions? Could results be identical across hosts for the wrong
   reason (e.g. the gradient is global)?
2. Is the C5 explanation (bf16 near-tie sensitivity on a repeated phrase) adequately supported, or could it hide a
   real bug (e.g. position/mask handling at long repeated contexts)?
3. Is a ~30% relative bf16-vs-fp32 gradient error plausible for this setup, and does it indicate anything that should
   be fixed before training (e.g. the outlier tokens dominating through clipping)?
4. What evidence is missing before the gate can be declared passed?
Report concrete flaws first (file:line), then judgements per item. Be terse.
