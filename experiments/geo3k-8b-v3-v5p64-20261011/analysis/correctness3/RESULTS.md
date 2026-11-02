# correctness3 (C2 exact on-policy gradients, C3 row-isolated buckets incl. 2048) — 2026-10-13 00:30-00:57 UTC
Code: dev-opt4 3286a8b staged files (gradient path = production); rows = correctness2 real completions (prompt width
1024; row a 4096 tokens, b/c 624 tokens); reference = audited fp32 (correctness2 Ref). Logs bench-<rank>.log.
Harness fixes before the run: wait target, stale pgrep pattern ([b]ench_correctness2.py), dev-opt4 paths (run.py.orig).

- Reference control: fp32 mb2 vs fp32 mb1 rel 1.1e-4, cos 1.0.
- C2 (old logps = None, ratio exactly 1; gradients are global, identical on all ranks):
  mb1 vs fp32 rel 0.736 cos 0.728; mb2 vs fp32 rel 0.479 cos 0.878 -> mb2 error = 0.65x mb1 (criterion <= 1.5x): PASS.
  mb1 repeat bit-identical. Per-parameter-group breakdown (mb1): error spread over all layers, no localized group.
- C3: row b bucket 3072 vs 4096: cos 0.993, rel 0.115 (each vs fp32 rel ~0.77); row c bucket 2048 vs 3072: cos 0.929,
  rel 0.370, smaller than either bucket's own error vs fp32 (0.653 / 0.781): PASS within C2 tolerance.
  Logps row c (bucket 2048 vs 3072) vs fp32, per rank: mean 0.0028-0.0104 vs 0.0028-0.0100, equal within noise.
- Pre-existing, unchanged: bf16 gradient cosine to fp32 ~0.73 (mb1) / 0.88 (mb2) on exactly on-policy rows.
- Not covered here: buckets 1024/1536/4480 (prompt width 384) — exercised functionally by integ-p384; logps at 4480 by c4p384.
