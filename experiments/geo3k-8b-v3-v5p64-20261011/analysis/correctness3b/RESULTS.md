# correctness3b: prompt width 384 + buckets 1024/1536/4480 vs the audited fp32 reference (2026-10-13 01:51-02:13 UTC)
Code: dev-opt4 3286a8b staged files (== merge code). Rows: correctness2 real completions; row d = row b's first 600
tokens (try1/: row c up to 900 tokens did not fit bucket 1024 at width 384 on some hosts; builder refused, no result);
row a = 4096 tokens. Prompt re-padded 1024 -> 384 after asserting the dropped columns are pad. Reference = fp32 at width
1024 (bucket 2048 for row d, 5120 for row a). Gradients exact on-policy (old logps None), global (same on all ranks).

Logps (per rank, mean |d| vs fp32):
- fp32 width 384 vs 1024: bitwise identical on all 8 ranks (max 0.0).
- row d bf16: width 1024/bucket 2048 vs width 384/bucket 1024: bitwise identical on all ranks (max 0.0); means 0.0028-0.0118;
  bucket 1536 0.0027-0.0116 (same as 2048/1024 per rank).
- row a bf16: width 1024/bucket 5120 0.0025-0.0085 vs width 384/bucket 4480 0.0020-0.0086.
Gradients:
- fp32 width 384 vs 1024: rel 1e-5, cos 1.0.
- row d: vs fp32 w1024/b2048 rel 0.614 cos 0.790; w384/b1024 rel 0.614 cos 0.790; w384/b1536 rel 0.636 cos 0.772;
  w384/b1024 vs w1024/b2048 cos 0.9995 (rel 0.031); b1536 vs b1024 cos 0.964 (rel 0.279, below each one's error vs fp32).
- row a: w1024/b5120 vs fp32 rel 0.780 cos 0.756; w384/b4480 rel 0.404 cos 0.918; w384 vs w1024 cos 0.831 (bf16 noise of
  a 4096-token row; both within the C2 tolerance, the new bucket closer to fp32).
-> width 384 is inert to logged precision (fp32 logps max |d| 0.0 at 4-decimal logging; fp32 gradients rel 1e-5); buckets 1024/1536/4480 within the existing bf16 noise: C3 PASS for the new configuration.
