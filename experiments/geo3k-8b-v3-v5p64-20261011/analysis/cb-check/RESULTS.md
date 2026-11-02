# Continuous batching (CB) vs grouped decode on TPU — 2026-10-12 22:13-22:32 UTC

Code: dev-opt4/source @ cf3c2fc (CB + Fable review fixes; tree sha 610ba132c9d1 on all 8 workers).
Flags: production rollout flags (QWEN3VL_DECODE_GROUP=2, KV_WRITE=shared_cond, LOGITS_F32=1, ...) +
QWEN3VL_DECODE_CB_SLOTS=128 ADMIT=16 SEGMENT=32 MIN_SLOTS=32. Base model weights (step 0 policy).
Per host: 48 real Geo3K train prompts x 8 = 384 rows (6 chunks of 64, as production), T=1, top_p=1, real stop tokens
(151645, 151643), 4096 new tokens, per-row seeds from the same chunk seeds. Order: grouped(seed 1), CB(seed 1),
grouped(seed 2), CB(seed 2). Harness: bench_cb_check.py / run.py; logs bench-<rank>.log; try1/ = run lost to a harness
key collision (grouped seed-1 timings only).

## Speed (warm = seed-2 runs; generation phase, slowest host gates)
CORRECTION (review 6, Fable): the `sec` values below start before the cross-host vision-shape barrier, so fast hosts
include waiting for the previous run's slowest host. Barrier-to-done (rollout_vision_buckets -> chunk 6/6 done), warm:
grouped 213.1 / 223.5 / 243.5 s (min/median/max), CB 159.3 / 167.1 / 180.7 s -> slowest host -25.8%, median -25%.
Cold barrier-to-done: CB 279-317 s vs grouped 282-313 s. The per-host table is kept for the record only.
| rank | grouped warm s | CB warm s | gain |
|---|---|---|---|
| 0 | 264.06 | 184.99 | -29.9% |
| 1 | 235.35 | 194.09 | -17.5% |
| 2 | 236.28 | 186.46 | -21.1% |
| 3 | 247.31 | 184.14 | -25.5% |
| 4 | 234.84 | 188.50 | -19.7% |
| 5 | 233.13 | 193.21 | -17.1% |
| 6 | 229.84 | 194.68 | -15.3% |
| 7 | 250.09 | 183.34 | -26.7% |
| slowest | 264.06 | 194.68 | **-26.3%** |
- Host spread shrinks: CB 183-195 s vs grouped 230-264 s.
- CB warm breakdown (per host): 24 admissions of 16 rows, prefill 26.0-28.1 s total (~1.1 s each), decode 131-153 s
  for 7,487-8,191 steps (~17.5 ms/step mean over pool sizes 128/64/32), 2 compactions (128->64->32).
- Cold (first call, compiles): CB 313-336 s vs grouped 288-317 s (+~20-30 s once per process: 16-row prefill shape,
  ring loop at 128/64/32, each compiled twice — uncommitted then committed inputs).
- Decode step cost by pool size (analysis/cb-bench, warm, rank 0): 16: 7.2, 32: 8.9, 64: 13.5, 96: 18.2, 128: 23.0,
  160: 27.5, 192: 32.2 ms. Simulation with these costs (analysis/cb-sim/sim3.py, v2 lengths) predicted -22% for 128/32.
- HBM: peak 52.3-52.5 GiB during these runs (same as grouped; the pool equals two 64-row caches).

## Correctness (seed-1 pair: same row seeds; CB changes each row's batch neighbours and its prefill batch from token 0)
- Token-identical rows: 597/3072 (56-91 per host); first divergence median 116-153 tokens; min 0 (first token is
  sampled from a 16-row instead of a 64-row prefill).
- |dlogp| on the shared prefix: mean 0.0058-0.0066 per host, p99 <= 0.091, max 0.71.
  Reference (group-check2 permuted-slot control, plain sampler, only the slot order changed): mean 0.0048-0.0071,
  p99 ~0.08, max <= 0.56 on 64 rows. CB is at the bf16 batch-composition noise floor.
- Distribution: seed 1 truncated 649 (grouped) vs 673 (CB) of 3072, mean length 1679.8 vs 1688.3, mean logp -0.4300 vs
  -0.4338; seed 2 truncated 626 vs 616, mean length 1671.2 vs 1664.7. No consistent direction.
- Prompt tokens returned identical (left-padded prompts).
- CPU: 106 passed, 1 skipped (analysis/cb-cpu/dev-opt4-cb3.log) incl. exact equivalence to batch decode per row.
- Reviews: Fable + Codex review 5 (analysis/reviews/review5-cb-*), no blocking defect; all should-fix items fixed (00a9136).

## Not yet done
- Real-trainer run with CB on (HBM with actor state resident, warm rollout per step, importance-ratio stats).
- Fable + Codex review of this evidence.

## Per-admission-group breakdown and answer accuracy (review 6 S4; breakdown/breakdown.py on worker 7 CPU, seed-1 dumps)
| subset | rows | identical | first-div median | acc grouped | acc CB |
|---|---|---|---|---|---|
| all | 3072 | 0.194 | 136 | 0.5586 | 0.5615 |
| fresh slots (groups 0-7) | 1024 | 0.192 | 138 | 0.5664 | 0.5771 |
| reused slots (groups 8-23) | 2048 | 0.195 | 134 | 0.5547 | 0.5537 |
| groups 8-11 / 12-15 / 16-19 / 20-23 | 512 each | 0.217 / 0.201 / 0.168 / 0.195 | 121 / 133 / 152 / 139 | | |
| either arm >= 3000 tokens (compaction survivors) | 1049 | | | 0.1907 | 0.1907 |
- Paired accuracy difference CB - grouped: +0.0029 +- 0.0057 (SE). No cliff for reused slots or late/long rows.
- Selecting long rows on one arm's own length is biased (CB>=3000: 0.180 vs 0.119; grouped>=3000: 0.113 vs 0.187,
  mirror image); counts >= 3000 tokens: 842 grouped vs 844 CB.
