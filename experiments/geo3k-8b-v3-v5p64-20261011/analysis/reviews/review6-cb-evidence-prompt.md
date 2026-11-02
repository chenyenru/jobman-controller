# Review 6: TPU evidence for continuous batching (CB) of training rollouts — READ-ONLY

Do not modify any file. Judge whether the evidence supports enabling CB for v3 training rollouts as "same sampling
distribution as today's grouped decode, within bf16 batch-composition noise" and the claimed speedup; list gaps.
Report findings with severity (blocking / should-fix / nit) and what you verified.

Code: dev-opt4/source (local git; 9d6d8f4 CB, cf3c2fc Fable fixes, 00a9136 Codex fixes). Code reviews:
analysis/reviews/review5-cb-fable.md (summary + resolution), analysis/reviews/review5-cb-codex.log (final section at end).
Evidence:
1. analysis/cb-check/RESULTS.md (+ bench_cb_check.py, bench-<rank>.log): 384 rows/host x 8 hosts, grouped vs CB with
   the same row seeds; row agreement, |dlogp| on shared prefixes, length/truncation/logp stats, warm timing.
   Reference noise floor: analysis/group-check2/RESULTS.md (permuted-slot control of the plain sampler).
2. analysis/integ-cb/RESULTS.md (+ events-*.log, run-*.log): real trainer, 2 rollout steps / 8 updates, vs
   analysis/integ-timing/RESULTS.md attempt7-full-candidate; importance-ratio stats (update_check lines) as a
   sampler-vs-trainer logp agreement check, HBM, timings.
3. analysis/cb-bench (decode ms/step vs pool size; try1/try3-ab dirs are harness mistakes explained in the session:
   committed replicated small arrays, and the second call recompiling), analysis/cb-sim (simulation).
4. CPU tests: analysis/cb-cpu/dev-opt4-cb3.log (106 passed, 1 skipped).
Context: analysis/GOAL.md (gate C1-C8; C7 = grouped decode same distribution), analysis/OPTIMIZATION-HANDOFF-2.md.

Questions: Is the agreement/statistics evidence adequate for a C7-style claim (what further check, if any, is cheap and
decisive)? Are the timing claims (generation -24..-26% on the slowest host; rollout step -13.5%) sound given cold/warm
and non-paired data? Any risk visible in the logs (recompiles per admission, HBM, stragglers, steps 11,103 tail)?
