# Review 6 (Fable, read-only): TPU evidence for continuous batching — 2026-10-12 ~23:20 UTC
Verdict: C7-style claim supported (method sound, numbers reproduce from logs, within group-check2 noise band; ratios
unchanged; no per-admission recompiles in warm runs; HBM peak 52.3-52.5 GiB in cb-check, 79.77 in trainer = unchanged).
Should-fix:
- S1 cb-check per-host timer included the previous run's cross-host barrier wait. Barrier->done warm: grouped
  213.1/223.5/243.5 s (min/median/max), CB 159.3/167.1/180.7 s; slowest-host gain -25.8%. Cold: CB 279-317 vs grouped
  282-313 s (the "+20-30 s cold" claim overstated; +3 s slowest).
- S2 dev-opt4 HEAD 62c2f47 (ring length = prompt + max_new) not yet run on TPU/CPU (tested code = 00a9136).
- S3 integ-cb table mixed metrics: like-for-like local_rollout_sec 313.4 -> 244.2 s (-22%); wall -13.5% correct
  (max over hosts 549.6 -> 477.1, -13.2%).
- S4 no per-admission-group / compaction-survivor breakdown, no reward comparison; row data not archived.
Nits: bench-<i>.log index != rank; compare() first-divergence median vs control's min not comparable; rank 0 decode
costs 5-10% slower than other ranks (sim conservative); tpu_driver log-permission noise counts; MIN_SLOTS=16 may trim
the tail ~20% (one more compile); compile structure as described.
Cheapest decisive check: per-admission-group agreement + reward from tokens-rank*.json on the workers (CPU).
## Resolution
- S1/S3: RESULTS tables corrected (cb-check/RESULTS.md, integ-cb/RESULTS.md).
- S2: CPU suite on 62c2f47 passed (cb-cpu/dev-opt4-cb4.log, 108 passed, 1 skipped); TPU run of HEAD pending (next trainer run).
- S4: see cb-check/breakdown (below, when done).
- S4 done: cb-check/RESULTS.md "Per-admission-group breakdown" (fresh vs reused identical 0.192/0.195; accuracy
  +0.29% +- 0.57% SE; symmetric long-row accuracy 0.1907 both). Token dumps archived in cb-check/breakdown/.
