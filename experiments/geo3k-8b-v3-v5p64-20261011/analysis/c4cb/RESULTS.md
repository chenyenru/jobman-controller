# C4 + continuous batching: sampler vs trainer per-token logps on every token (2026-10-13 00:58-01:22 UTC)
Code: dev-opt4 3286a8b staged files (== merge code). bench_c4cb.py (analysis/c4/bench_c4.py extended; generation moved
outside the actor-mesh context: try2/ failed with incompatible devices when generating inside `with mesh:`).
Base model weights (frozen). |d| = |trainer logp - sampler logp| per sampled token; clip = fraction of tokens whose ratio
exp(d) leaves [0.8, 1.28].

## C4 formal: pre-merge production numerics ("today": bf16 LM-head logits, trainer mb1) vs merged candidate (f32 logits,
mb2); 64 rows/host, same seeds
| per host | today | candidate |
|---|---|---|
| mean |d| | 0.0150-0.0196 | 0.0073-0.0094 |
| p99 | 0.1775-0.194 | 0.086-0.096 |
| p99.9 | 0.276-0.327 | 0.163-0.204 |
| outside clip | 0.28-0.43% | 0.021-0.061% |
| max | 0.50-1.47 | 0.47-1.29 |
-> spread halved; C4 ("no worse than today"): PASS.

## Grouped decode vs continuous batching (both candidate numerics), 384 rows/host x 8 (6.94M grouped / 7.00M CB tokens), same seeds
Per host, all tokens: grouped mean 0.00819-0.00883, rms 0.0211-0.0217, p99 0.0887-0.0914, clip 0.036-0.044%;
CB mean 0.00823-0.00882, rms 0.0210-0.0216, p99 0.0882-0.0911, clip 0.038-0.044%. Max single token: grouped 0.94-2.27,
CB 0.98-2.16.
| subset (pooled over hosts) | grouped mean / clip | CB mean / clip |
|---|---|---|
| admission groups 0-7 (fresh slots) | 0.00881 / 0.039% | 0.00878 / 0.041% |
| groups 8-23 (reused slots) | 0.00853 / 0.040% | 0.00853 / 0.040% |
| positions < 1024 | 0.00888 / 0.076% | 0.00890 / 0.079% |
| 1024-2047 | 0.00865 / 0.019% | 0.00864 / 0.019% |
| 2048-3071 | 0.00841 / 0.016% | 0.00838 / 0.017% |
| >= 3072 (ring wrap, compactions) | 0.00822 / 0.019% | 0.00818 / 0.018% |
-> CB's per-token sampler-trainer error distribution matches grouped decode's in every subset (not tokenwise equality) (answers review 6 Codex #2/#3).
Single-token extremes of ~2.2 nats (ratio ~9-10) occur under grouped decode too: the integ-p384 ratio-13.5 token
(2.6 nats) is the same bf16 tail class (c4p384 measures width 384 directly).
gen_sec here is cold (compiles) and not a timing comparison.
