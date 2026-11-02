## sft-update618 vs base-step0 (held-out 445)

| Metric | sft-update618 | base-step0 |
|---|---:|---:|
| Rows available | 445/445 | 445/445 |
| Primary (answers.py), pre-registered | 140/445 (31.5%) | 43/445 (9.7%) |
| Strict (Math-Verify 0.9.0) | 136/445 (30.6%) | 52/445 (11.7%) |
| Turn-cut sensitivity, primary (post hoc, disclosed) | 140/445 (31.5%) | 46/445 (10.3%) |
| Turn-cut sensitivity, strict (post hoc, disclosed) | 136/445 (30.6%) | 63/445 (14.2%) |
| Primary-only / strict-only credit | 4 / 0 | 6 / 15 |
| Extraction failure (answers.py finds no answer) | 7/445 (1.6%) | 128/445 (28.8%) |
| Strict parser finds nothing | 5/445 (1.1%) | 50/445 (11.2%) |
| Truncated at 8,192 tokens | 22/445 (4.9%) | 233/445 (52.4%) |
| Stop: `<turn|>` / `<eos>` / length | 423 / 0 / 22 | 212 / 0 / 233 |
| Correct among stopped (primary / strict) | 140 / 136 of 423 | 30 / 36 of 212 |
| Correct among truncated (primary / strict) | 0 / 0 of 22 | 13 / 16 of 233 |
| Tokens: mean / median / p90 / p95 / max | 995 / 527 / 1328 / 3456 / 8192 | 4396 / 8192 / 8192 / 8192 / 8192 |
| Median tokens of stopped rows | 512 | 148.0 |
| Starts with `<think>` | 445/445 (100.0%) | 0/445 (0.0%) |
| Has `</think>` | 423/445 (95.1%) | 3/445 (0.7%) |
| `<think>` opened, never closed | 22/445 (4.9%) | 1/445 (0.2%) |
| Boxed after `</think>`: 0 / 1 / 2+ / no `</think>` | 0 / 422 / 1 / 22 | 3 / 0 / 0 / 442 |
| format_ok (manifest: think open+close, exactly one balanced box after) | 422/445 (94.8%) | 0/445 (0.0%) |
| Exact training form (`<think>`…`</think>\n\boxed{…}` and nothing else) | 422/445 (94.8%) | 0/445 (0.0%) |
| No `\boxed` anywhere | 22/445 (4.9%) | 394/445 (88.5%) |
| Repetition (manifest rule) | 22/445 (4.9%) | 201/445 (45.2%) |
| Repetition and truncated | 15/445 (3.4%) | 197/445 (44.3%) |
| Language mixing (Thai/CJK/Cyrillic/Arabic/Devanagari) | 0/445 (0.0%) | 0/445 (0.0%) |
| Other non-Latin letters (rows, by script) | 0 | 0 |
| Stray braces (manifest rule) | 0/445 (0.0%) | 51/445 (11.5%) |
| `\boxed{..}}` double close | 0/445 (0.0%) | 0/445 (0.0%) |
| Unbalanced `{`/`}` in scored text | 3/445 (0.7%) | 25/445 (5.6%) |
| Fake `<|turn>` opened | 0/445 (0.0%) | 134/445 (30.1%) |
| Other-family template tokens as text | 0/445 (0.0%) | 12/445 (2.7%) |

### Per source (primary / strict / turn-cut primary / turn-cut strict; truncated)

| Source | sft-update618 | base-step0 |
|---|---:|---:|
| math | 105/244 · 103 · 105 · 103; trunc 4 | 29/244 · 37 · 31 · 44; trunc 113 |
| omni_math | 27/134 · 25 · 27 · 25; trunc 10 | 9/134 · 9 · 10 · 13; trunc 77 |
| olympiadbench | 5/34 · 5 · 5 · 5; trunc 2 | 1/34 · 1 · 1 · 1; trunc 23 |
| numina_olympiads_ref | 3/26 · 3 · 3 · 3; trunc 5 | 4/26 · 5 · 4 · 5; trunc 18 |
| olymmath | 0/7 · 0 · 0 · 0; trunc 1 | 0/7 · 0 · 0 · 0; trunc 2 |

### Paired with base-step0 on the same 445 question ids (exact McNemar)

| Scoring | base | sft-update618 | base only (b) | sft-update618 only (c) | both | neither | p (two-sided) |
|---|---:|---:|---:|---:|---:|---:|---:|
| primary | 43 | 140 | 7 | 104 | 36 | 298 | 2.8e-23 |
| strict | 52 | 136 | 11 | 95 | 41 | 298 | 7.73e-18 |
| turn_cut_primary | 46 | 140 | 7 | 101 | 39 | 298 | 1.84e-22 |
| turn_cut_strict | 63 | 136 | 11 | 84 | 52 | 298 | 4.52e-15 |

Length: mean 994.6 vs 4396.3 tokens (ratio 0.226); sft-update618 longer on 188, shorter on 240.
