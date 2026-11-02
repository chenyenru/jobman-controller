# C4 at prompt width 384: CB sampler vs trainer per-token logps on every token (2026-10-13 01:23-01:32 UTC)
Same 384 rows/host and seeds as analysis/c4cb (P2, seed 13); rollout.prompt_length 384 (CB ring 4480); trainer logps at
max_seq_len 4480 (buckets [1024,1536,3072,4096,4480] config). Code: dev-opt4 3286a8b staged files (== merge code).
try1/ = harness failure (generation inside the actor-mesh context), stopped before running.

Per host, all tokens (6.96M pooled): mean |d| 0.00824-0.00889, rms 0.0212-0.0218, p99 0.0881-0.0915, p99.9 0.176-0.185,
outside clip [0.8,1.28] 0.037-0.045%, max single token 0.98-2.15.
Pooled subsets: groups 0-7 0.00880 / 0.043%; groups 8-23 0.00857 / 0.041%; positions <1024 0.00889 / 0.080%;
1024-2047 0.00870 / 0.020%; 2048-3071 0.00847 / 0.017%; >=3072 0.00821 / 0.020%.
-> identical to grouped and CB at width 1024 (analysis/c4cb: means 0.0082-0.0088, clip 0.036-0.044%, max up to 2.27).
The integ-p384 update-4 ratio 13.5 (one token, 2.6 nats) belongs to the same bf16 single-token tail.
