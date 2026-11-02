# Cold-start review dispositions (2026-10-22 ~12:45 UTC)

Codex: "Blocking issues: yes" (review-codex.log). Fable: "Blocking issues: no". All accepted findings are fixed in the
deployed code (entry 8714c041b519; 106 tests per run dir + 6 real-JAX fast-init tests pass).

| Finding | Disposition |
|---|---|
| Codex #1 compile_cache.py missing from the staging BUNDLE | Fixed: in BUNDLE (staged + manifest-verified). |
| Codex #2 / Fable #5 publish blocks the tick up to 900 s | Fixed: maybe_publish_cache runs it in a background thread; observation never waits. |
| Codex #3 first-progress publish misses fresh executables; ERROR/EMPTY never retried | Fixed: publish after the 2nd new step (step-1 executables past the 60 s quiet window); ERROR retried 3x, 10 min apart; NO_NEW_ENTRIES terminal. |
| Codex #4 region verified only after download | Fixed: compile_cache._check_region (metadata zone + bucket location, both us-east5) before any download/upload. |
| Codex #5 recovery tests could reach GCS/SSH | Fixed: ctl fixture stubs cache_bucket (raises) and publish_compile_cache. |
| Fable #1 key recomputed at publish | Fixed: key fixed at launch (attempt.compile_cache_key), reused at publish. |
| Fable #2 JAX process 0 need not be cloud worker 0 | Fixed: probe every worker's cache entry count; publish from the unique largest (process 0 is the only writer), else NO_NEW_ENTRIES. |
| Fable #3 any restore failure permanently marks the key bad | Fixed: downloads retried 3x in restore(); failures labelled kind=integrity or io; integrity marks bad at once, io only on the 2nd failure of the key. |
| Fable #4 leftovers / disk growth | Fixed: compile_cache.py prepare (every attempt) prunes other attempts' jax-cache-<run_id> dirs and leftover tars; .part removed on failure. |
| Fable #6 a verified cache entry crashing production on an unvalidated layout would disable it | Accepted risk (JAX _cache_read treats unreadable entries as misses; quiet window guards partial files); noted. |
| Q1 fast init semantics | Both: no zero-filled leaf is used before replacement (MaxText deletes + restores weight-like leaves; the first coverage-checked sync replaces every layers_N Param before any rollout; embeddings stay exact). Warm-up on zero layer weights is value-independent (KV blocks fixed by override). Unverified on TPU until the first attempt runs. |
