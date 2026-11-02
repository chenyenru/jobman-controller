# Review 8 (final confirmation of merge-20261013), 2026-10-13 ~02:20 UTC
Fable: all review-7 items resolved in files; 40 hashes, manifest 93fed1e4ecce, evidence/open items and 13-file apply list
verified; results match logs; GO for applying (v3 PAUSED). Nit: watch_eval.py grep without -a (fixed).
Codex (review8-final-codex.log, final section): GO for applying; nits: correctness3b "exactly inert" overstated (fp32
grads rel 1e-5), manifest "CB = grouped" means comparable error distributions, ratio-13.5 attribution is an inference,
c4cb p99 min 0.1775 and CB token count 7.00M. All fixed in RESULTS files and evidence.json before applying.
