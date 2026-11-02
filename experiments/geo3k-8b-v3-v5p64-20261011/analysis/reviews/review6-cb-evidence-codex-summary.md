# Review 6 (Codex, read-only) summary — full log: review6-cb-evidence-codex.log (final section)
No blocking finding; qualified C7 claim accepted ("CB empirically consistent with grouped sampling within bf16
batch-composition noise"), supports enabling 128/16/32/min 32 with the tested settings.
Should-fix: (1) matching timing boundaries: standalone slowest host -26.3% (Fable barrier-corrected: -25.8%), trainer
313.38 -> 244.24 s (-22.1%), whole step rank 0 547.8 -> 474.1 s (-13.45%); (2) survivorship bias of prefix-only
|dlogp|: do a fixed-token comparison covering late admissions/reused slots/wrap/compactions; (3) ratio mean/min/max
do not establish C4 spread: add |dlogp| quantiles/RMS + clip fractions at frozen weights; (4) report speedups as
observed warm measurements; (5) log admission cursor / live rows / steps by pool size for the tail.
Nit: warm decode steps 7,615-8,191 (7,487 was cold); RESULTS "not yet done" section stale.
## Resolution plan
(1) done in RESULTS. (2)+(3): run analysis/c4 (sampler-vs-trainer per-token |dlogp| on every token of every row,
teacher-forced reference) with grouped vs CB rollouts at frozen weights. (4) wording. (5) add CB progress logging.
