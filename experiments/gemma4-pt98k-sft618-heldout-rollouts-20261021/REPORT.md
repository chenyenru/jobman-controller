# Gemma 4 26B-A4B PostTraining9.8k SFT, update 618: held-out rollouts

Analyzed 2026-10-21 and extended on 2026-10-22 with SFT updates 103 and 309 and the AIME results so far. Analysis is
read-only: scores are as recorded by the eval's `score.py`, and nothing was re-scored, regenerated or rescheduled. The
sections after the update keep the 2026-10-21 SFT-618 vs base analysis.

## Update 2026-10-22: checkpoint progression (base → 103 → 309 → 618)

All four checkpoints are final as of 09:54 UTC on 2026-10-22. Each has `summary.json`, and the `generations.jsonl`
sha256 values are:

| Checkpoint | `generations.jsonl` sha256 |
|---|---|
| Base | `898ba632…` |
| SFT-103 | `cf7c8da5…` |
| SFT-309 | `8562bbc8…` |
| SFT-618 | `f4100541…` |

The numbers below are read from each checkpoint's `jobs/*.scored.jsonl`. The page build checks them against every
`summary.json`. It also checks the paired counts for all three SFT checkpoints against the eval's own
`results/comparison.json`, and they match exactly.

**Most of the held-out gain is already in place by update 103 (a third of an epoch).** The three SFT checkpoints
cannot be told apart.

| Held-out 445 | Base | SFT-103 | SFT-309 | SFT-618 |
|---|---:|---:|---:|---:|
| Primary (pre-registered) | 43 (9.7%) | 131 (29.4%) | 140 (31.5%) | 140 (31.5%) |
| Strict | 52 (11.7%) | 128 (28.8%) | 137 (30.8%) | 136 (30.6%) |
| Turn-cut primary / strict (post hoc) | 46 / 63 | 131 / 128 | 140 / 137 | 140 / 136 |
| Hand-audited (both graders agree) | not audited | 130 | 138 | 138 |
| vs base, primary: b / c, p | – | 11 / 99, 7.4×10⁻¹⁹ | 10 / 107, 1.2×10⁻²¹ | 7 / 104, 2.8×10⁻²³ |
| vs base, turn-cut strict: b / c, p | – | 14 / 79, 3.6×10⁻¹² | 17 / 91, 2.1×10⁻¹³ | 11 / 84, 4.5×10⁻¹⁵ |
| Hit the 8,192 budget | 233 | 22 | 24 | 22 |
| Exact training format | 0 | 423 | 419 | 422 |
| Median tokens | 8,192 | 537 | 523 | 527 |

**Between SFT checkpoints (primary scorer, exact McNemar):**
- 103 vs 618: 31 questions only 103 gets right, 40 only 618 gets right; p = 0.34.
- 103 vs 309: 33 vs 42; p = 0.36.
- 309 vs 618: 33 vs 33; p = 1.

About 70 questions change answer between any two SFT checkpoints, with no net direction.

**By source, primary scorer:**

| Source | n | Base | SFT-103 | SFT-309 | SFT-618 |
|---|---:|---:|---:|---:|---:|
| MATH | 244 | 29 | 96 | 103 | 105 |
| Omni-MATH | 134 | 9 | 23 | 29 | 27 |
| OlympiadBench | 34 | 1 | 6 | 5 | 5 |
| Numina-olympiads | 26 | 4 | 6 | 3 | 3 |
| OlymMath | 7 | 0 | 0 | 0 | 0 |

Numina is the only source that falls after update 103, from 6 to 3 of 26. With 26 questions that is within noise.

**AIME (correct out of 30; 16,384 new tokens; all final):** the primary scorer, the strict scorer and the integer
check agree in every cell. No checkpoint gets more than 2 of 30; this is an AIME floor effect, not a signal.

| | AIME 2024 | AIME 2025 |
|---|---|---|
| Base | 0 (29 hit the budget) | 0 (17 hit the budget) |
| SFT-103 | 1 (4 hit the budget) | 0 (1 hit the budget) |
| SFT-309 | 2 (2 hit the budget) | 0 (1 hit the budget) |
| SFT-618 | 1 (3 hit the budget) | 0 (0 hit the budget) |

**The grader audit now covers every SFT checkpoint.** Every SFT row where the primary and strict scorers disagree
was read by hand:
- **SFT-103 (3 rows):**
  - #122 and #371 are correct answers that strict misses.
  - #372 is a primary false credit. The output loops to the budget without answering, and primary picks "20" out of
    a repeated fraction line.
  - Audited count: 130.
- **SFT-309 (3 rows):**
  - #122 is correct; strict misses it.
  - #355 is a primary false credit. The output loops to the budget and never answers; primary extracts "x = 0".
  - #371 is a primary false credit. It boxes "1:00 a.m. Tuesday", but gold is 1 p.m. Monday.
  - Audited count: 138.
- **SFT-618:** unchanged at 138.
- **Base:** its 21 disagreements were not audited.

The pre-registered scorer can credit an output that never produced an answer. This happened twice, and both were
loops.

**Hardware per held-out row** (each job records its accelerator):

| | v5p-64 | v6e-8 | v6e-32 |
|---|---:|---:|---:|
| Base | 112 | 141 | 192 |
| SFT-103 | – | 301 | 144 |
| SFT-309 | – | 317 | 128 |
| SFT-618 | – | 48 | 397 |

Hardware alone changes some greedy outputs at near-ties. On base held-out 0-15 with the same layout and decode
batch 16:
- a v6e-32 and the v5p-64 gave the same first 32 tokens on **12/16** questions and identical full outputs on 7/16;
- base got 6 right on the v5p-64 and 4 on the v6e-32;
- on the same v6e-32, the split and unsplit KV-cache layouts agreed on 14/16 prefixes.

Source: `eval/results/layout-probes/v6e-32-control-beb0eb7de1b9.json`.

This noise is small next to the gaps between base and SFT. It is not small next to the gaps between SFT checkpoints:
SFT-309 and SFT-618 differ on 66 questions, and 269 of their 445 rows ran on different hardware. Part of that churn
can be hardware.

**Not included:** the RLVR run A rollout statistic (39% of problems at 0/8 at T = 0.9). I could not locate its source
file to verify it, so it is left out of both this report and the page.

## Summary (SFT-618 vs base, 2026-10-21)

- **SFT-618 solves 140/445 (31.5%) under the pre-registered primary scorer and 136/445 (30.6%) under the strict scorer.**
  The turn-cut sensitivity score is identical, because SFT-618 never opens a fake `<|turn>`. Base step 0 scores 43/445
  (9.7%) primary and 52/445 (11.7%) strict.
- **On all 445 paired questions** SFT-618 is far ahead under every scoring (exact McNemar):
  - primary: 140 vs 43 (SFT-only 104, base-only 7, p = 3×10⁻²³);
  - strict, with turn cut, the scoring most favourable to base: 136 vs 63 (84 vs 11, p = 5×10⁻¹⁵).
- **The model does what it was trained to do.** All 445 outputs start with `<think>`, and 422 are exactly
  `<think>…</think>\n\boxed{X}` followed by a `<turn|>` stop. The median length is 527 tokens, against a training-target
  median of 489.
- **The Gemma-3 1B failure does not recur.**
  - Only 22/445 (4.9%) hit the 8,192-token budget, against 441/445 for the old 1B greedy SFT.
  - There is no language mixing, no Thai, no stray or extra `}`, no fake turns and no foreign template tokens.
- **The failure mode now is fluent, confident, wrong reasoning.** The outputs never self-correct: "Wait" appears 0 times
  in 445 outputs. Accuracy falls on harder sources: MATH 43%, Omni-MATH 20%, OlympiadBench 15%, Numina 12%,
  OlymMath 0/7. SFT beats base on MATH and Omni-MATH and points the same way on OlympiadBench. Numina is the one
  source where it does not: base 4, SFT 3 of 26.

## Identity and links

- **Protocol: manifest v7.** Path:
  `/home/rebecca/repo/sft-rl-code-gemma4-pt98k-eval/experiments/gemma4-26b-a4b/posttraining98k-sft/eval/manifest-v7.json`,
  sha256 `fe932b0800b72ed78610c8aec735e0e8a3225d6ccb8fb3ddd287f913a00ca81e`.
- **The SFT-618 rows were generated under `manifest-v8.json`** (same directory), sha256
  `8fcdaccdb13f7a684820dd3ace04f3da0ff09c1d5acac550929fb25a785cece7`.
  - v8 is v7 plus a same-hardware control that validated the v6e-32 layout. Its `status` reads: "Protocol, scoring,
    checkpoints, layouts and evaluator files are v7 unchanged". I checked the diff: only `layout_probe.control`,
    `probe_outcome_v7`, `compatible_manifests` and the code revision differ, and the evaluator file hashes are identical.
  - Base rows carry the compatible manifests v4 `89425010…`, v6 `3c6fa8ab…` and v8.
- **Checkpoint:** `gs://rebecca_east5/gemma4-posttraining98k-sft/gemma4-26b-a4b-pt98k-sft-r1/checkpoints/1236/model_params`.
  Its `_CHECKPOINT_METADATA` sha256 is `d66c7e2838324e09f2d2238fab9f2f25df0316f84361a303f734e91b8cb41710`. This is
  update 618 of 618 (2 epochs, batch 32, LR 1e-5, seq 8192).
- **Protocol:**
  - 0-shot, prompt `<bos><|turn>user\n{question}<turn|>\n<|turn>model\n`; greedy decoding, bf16.
  - 8,192 new tokens; stops `<turn|>` (106) and `<eos>` (1).
  - Primary scorer: `answers.py`. Strict scorer: Math-Verify 0.9.0. Both score the text after the last `</think>`.
- **Generations:** `/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/results/sft-update618/jobs/heldout445-*.scored.jsonl`.
  There are 11 files with 445 rows and no duplicates; their hashes are in the appendix. `generations.jsonl` is written
  only after the SFT-618 AIME units finish.
- **Hardware:** SFT-618 ran on v6e-32 at decode batch 32 (397 rows) and v6e-8 at decode batch 4 (48 rows).
- **W&B:** [gemma4-pt98k-eval-sft-update618-8fcdaccd](https://wandb.ai/yec01764/gemma4-posttraining98k-sft/runs/gemma4-pt98k-eval-sft-update618-8fcdaccd).
  Checked through the API: `questions_done` 445, config `manifest_sha256` = v8. The base run is
  [gemma4-pt98k-eval-base-step0-5d684671](https://wandb.ai/yec01764/gemma4-posttraining98k-sft/runs/gemma4-pt98k-eval-base-step0-5d684671).

## Scores

| | SFT-618 | base-step0 |
|---|---:|---:|
| Primary (`answers.py`), pre-registered | **140/445 (31.5%)** | 43/445 (9.7%) |
| Strict (Math-Verify 0.9.0) | **136/445 (30.6%)** | 52/445 (11.7%) |
| Turn-cut sensitivity, primary (labeled post hoc) | 140/445 (31.5%) | 46/445 (10.3%) |
| Turn-cut sensitivity, strict (labeled post hoc) | 136/445 (30.6%) | 63/445 (14.2%) |
| Credited by primary only / by strict only | 4 / 0 | 6 / 15 |
| Extraction failure (primary finds no answer) | 7/445, all truncated | 128/445 |
| Strict parser finds nothing | 5/445 | 50/445 |

**Grader audit (the 4 disagreements, read by hand):**
- Two primary credits are false positives:
  - row 110 `geometry_729` boxes `24\pi` against gold 24. The question asks for π times the difference, and the
    radii are wrong too.
  - row 355 `omni_math:245` boxes `f(x) = 0` alone against the gold "f(x)=0 and f(x)=x²". The 2026-09-11 Qwen audit
    flagged the same id.
- Two strict rejections are false negatives:
  - row 122 boxes `k < -\dfrac{1}{5}` against gold \((-\infty,-\frac15)\);
  - row 371 boxes `1:00\text{ p.m.}` against gold "1 p.m. Monday". The reasoning names Monday, but the box drops it.
- Both graders agree on **138/445 (31.0%)** after this audit.
- A string screen of the 283 stopped rows that both graders reject, plus a check of the 13 credited rows whose box is not a
  string match of gold, found no other grader errors. Row 332's \((524288k)^{4/19}\) is correctly equal to
  \(16k^{4/19}\). This is a screen, not a full manual regrade.

### Paired with base-step0 on all 445 question ids (exact two-sided McNemar)

| Scoring | base | SFT-618 | base only (b) | SFT only (c) | both | neither | p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary (pre-registered) | 43 | 140 | 7 | 104 | 36 | 298 | 2.8×10⁻²³ |
| Strict | 52 | 136 | 11 | 95 | 41 | 298 | 7.7×10⁻¹⁸ |
| Turn-cut primary (post hoc) | 46 | 140 | 7 | 101 | 39 | 298 | 1.8×10⁻²² |
| Turn-cut strict (post hoc) | 63 | 136 | 11 | 84 | 52 | 298 | 4.5×10⁻¹⁵ |

**Base-only correct (strict, 11 rows):**
- `algebra_100`, `algebra_1215`, `algebra_1452`, `counting_and_probability_24`, `geometry_729`, `number_theory_406`;
- Numina `196175` and `196373` (both truncated by SFT);
- `omni_math:1496`, `omni_math:508` and `omni_math:917`.

Row 508 (gold 40) is a typical SFT miss: it tests \(x = 1, 2, …\) and stops at "421 is not a prime number because
\( 421 = 13 \times 31 \)". 13 × 31 = 403, and 421 is prime. Base answered "$x = 40$" in 31 tokens.

The turn-cut scoring was added because base often opens a fake new turn. It narrows the gap but does not change the
conclusion.

### Per source

The held-out file runs MATH 0-243, Numina 244-269, OlymMath 270-276, OlympiadBench 277-310 and Omni-MATH 311-444.
Each cell gives base → SFT with the McNemar discordant counts b (base only) and c (SFT only).

| Source (n) | SFT-618 primary · strict | SFT truncated (base) | SFT median tokens | Primary: base → SFT | Strict: base → SFT | Turn-cut strict: base → SFT |
|---|---:|---:|---:|---:|---:|---:|
| MATH (244) | 105 (43.0%) · 103 | 4 (113) | 417 | 29 → 105 (b 4, c 80, p 2×10⁻¹⁹) | 37 → 103 (b 6, c 72) | 44 → 103 (b 5, c 64) |
| Omni-MATH (134) | 27 (20.1%) · 25 | 10 (77) | 692 | 9 → 27 (b 2, c 20, p 1×10⁻⁴) | 9 → 25 (b 3, c 19, p 9×10⁻⁴) | 13 → 25 (b 4, c 16, p 0.012) |
| OlympiadBench (34) | 5 (14.7%) · 5 | 2 (23) | 604 | 1 → 5 (b 0, c 4, p 0.13) | 1 → 5 | 1 → 5 |
| Numina-olympiads (26) | 3 (11.5%) · 3 | 5 (18) | 800 | 4 → 3 (b 1, c 0) | 5 → 3 (b 2, c 0, p 0.5) | 5 → 3 |
| OlymMath (7) | 0 · 0 | 1 (2) | 610 | 0 → 0 | 0 → 0 | 0 → 0 |

## Diagnostics (n = 445 each)

| | SFT-618 | base-step0 |
|---|---:|---:|
| Truncated at 8,192 | **22 (4.9%)** | 233 (52.4%) |
| Stop `<turn|>` / `<eos>` / length | 423 / 0 / 22 | 212 / 0 / 233 |
| Correct among stopped / among truncated (primary) | 140/423 / 0/22 | 30/212 / 13/233 |
| Tokens: mean / median / p90 / p95 / max | 995 / 527 / 1,328 / 3,456 / 8,192 | 4,396 / 8,192 / 8,192 / 8,192 / 8,192 |
| Paired length | mean 995, 0.23× base; shorter on 240, longer on 188 | median of stopped rows 148 |
| Starts with `<think>` / has `</think>` | 445 / 423 | 0 / 3 |
| `<think>` never closed | 22, exactly the truncated rows | 1 |
| Boxed answers after `</think>`: exactly 1 / 2 | 422 / 1 | 0 / 0 |
| Exact training form `<think>…</think>\n\boxed{X}` | **422 (94.8%)** | 0 |
| Repetition (manifest rule) | 22 (15 of them truncated) | 201 (197 truncated) |
| Language mixing (Thai, CJK, Cyrillic, Arabic, Devanagari, or any other non-Latin letters) | **0** | 0 |
| Stray braces after the final box; `\boxed{…}}` double close | **0; 0** | 51; 0 |
| Unbalanced `{`/`}` in the scored text | 3 (all truncated, no `</think>`) | 25 |
| Fake `<|turn>` opened | **0** | 134 (30.1%) |
| Other model families' template tokens as text | 0 | 12 |

Training-target completions (`data/manifest.json`) are p50 489, p99 2,237 and max 8,140 tokens. SFT-618's stopped
outputs (median 512) match that distribution. Lengths grow with difficulty: MATH median 417, Omni-MATH 692, Numina 800.

## What the model actually does (read by hand)

**Correct answers** look like the canonicalized teacher solutions it was trained on. Each is a short, linear, numbered
derivation inside `<think>`, boxed once inside and once after. For example, row 15 (gold 23/4) is a clean Vieta
derivation, and row 380 is:

> \(x + y = 2 + 8 = 10\)  … Thus, the value of \(x + y\) is \(\boxed{10}\). `</think>` `\boxed{10}`

Style signatures across the 445 match the training targets (9,888 rows, `data/train.jsonl`):

| Signature | SFT-618 | Training targets |
|---|---:|---:|
| `##`/`###` section headers | 82/445 (18%) | 1,790/9,888 (18%) |
| "Final Answer: The final answer is" | 14/445 (3%) | 832/9,888 (8%) |
| "Wait" | 0/445 | 1/9,888 |
| Boxed answer inside `<think>` as well as after `</think>` | 419/445 | |

The targets are polished solutions, not exploratory traces, and the model reproduces that: it writes a solution, not a
search. This is the most likely reason it never backtracks.

**Wrong answers that stop (283 of 423 stopped rows)** are coherent, well-formatted and confidently wrong. The model
makes one pass, never checks its result, and accepts impossible results:

- Row 0 `algebra_100` (gold 98, boxed 968): "The largest \( m \) that satisfies the condition and is less than 100 is
  \( m = 21 \)". It applies the <100 bound to \(m\) instead of the band size.
- Row 7 `algebra_1215` (gold 11.25, boxed `\text{No solution}`): "Because \(\lceil x \rceil\) is an integer, the
  product must be an integer". This is a false premise. Base answered "$x = 11.25$" in 10 tokens.
- Row 300 `olympiadbench:2798` (gold 75, boxed −180): "the angle bisector \(AM\) … is also the perpendicular bisector
  of \(BC\)". The trisector is treated as the bisector, the result is "\(\alpha = 540^\circ\)", and it concludes
  "\(\angle ACB = -180^\circ\)" with no sanity check.
- Row 290 `olympiadbench:2524` (gold \(2^{-2/3}\), 8): a sign slip leads to "Since the discriminant is negative, there
  are no real solutions", and it boxes `0`.
- Row 260 Numina `196634` (gold (−1,−1,−1) and (1,1,1)): it finds both, adds two unverified spurious triples, and
  boxes all four.
- Row 13 `algebra_1482` (gold 16, boxed 8): it computes \(s(t(1))\) instead of solving \(t(x)=1\).

**Truncated answers (22)** all leave `<think>` open with no box. They score 0 and make up all 7 primary extraction
failures. By source: Omni-MATH 10, Numina 5, MATH 4, OlympiadBench 2, OlymMath 1. A tail is counted as an exact loop when its last three periods are identical. They fall into four types:
- **Exact loops (12):**
  - Equation loops: rows 145, 146, 308, 407 and 422. Row 145, for example, repeats
    `\prod_{i=1}^5 (x_i^2 + 2) = \prod_{i=1}^5 (x_i^2 + 2) = …` to the budget.
  - Sentence or paragraph loops: rows 105, 240, 258, 259, 262, 354 and 364. Row 354, for example, repeats "This means
    for each arc, the numbers must be in increasing order from 1 to the endpoint of the arc."
- **Runaway enumeration (6):** row 251 counts "…, 24, 25, 26, …, 63, 6"; row 286 tries "\(m = 1, 2, …, 220\)" one by
  one. Rows 326, 357, 390 and 408 also enumerate.
- **Long attempts that drift without a fixed loop (3):** rows 254, 276 and 415.
- **Letter stutter (1):** row 420 (`omni_math:422`): "Let $QQQQQQQQ(x) = f(x) - x$. Then $QQQQQQQQ(f(x)+y) =
  QQQQQQQQ(y)$."

This is the only place the old failure shows up. It covers 4.9% of rows, 18 of them from the olympiad sources.

**The repetition flag** also fires on 7 rows that stop. Of these:
- Rows 1 and 355 are structured case lists. Row 1, for example, repeats "This term does not contribute to the
  \(x^2\) term".
- The other 5 enumerate cases repetitively but stop.

Excerpts of every group are in `out/samples-sft-update618.md`; the same groups for base are in
`out/samples-base-step0.md`.

## Compared with the earlier Gemma-3 1B PostTraining9.8k SFT

The protocols differ, so these are qualitative contrasts, not a matched test. The 1B ran at 16,384 tokens, greedy and
sampled, and used a different repetition detector (`rollout_diagnostics_20260905`).

| Failure mode in the 1B run | Gemma-3 1B SFT (step 50) | Gemma 4 26B-A4B SFT-618 | Recurs? |
|---|---|---|---|
| Near-zero accuracy | 2/445 sampled, 3/445 greedy (base 1-6/445) | 140/445 primary, 136 strict, 138 audited | No |
| Budget exhaustion | 441/445 greedy, 20/445 sampled | 22/445 | Rarely, on hard problems only |
| Repetitive or looping output | 431/445 greedy | 22/445 flagged (15 truncated); 12 exact loops | Rarely |
| Length blow-up vs base | 7.3× base | 0.23× base (mean, paired) | No; matches the training length |
| Language mixing (Devanagari, Cyrillic, Indonesian) | present | 0/445 | No |
| Thai tokens, extra `}` (Qwen3 runs on this data) | present | 0/445 Thai, 0 stray or double `}` | No |
| Malformed maths, numeric loops (`1-1-1-1-3`) | present | 1 letter stutter (row 420), 6 runaway enumerations | Rarely |
| Lenient primary scorer credits garbage | the 1B's credits were malformed fragments | 2 primary false positives, both clean but wrong boxed answers | Lenient scoring remains; the inputs are clean |

The 2026-09-07 note hypothesized that the 1B failed because it got far too few optimizer updates (about 50). These
rollouts fit that hypothesis: 618 updates on a 26B-A4B base gave a model that has fully learned the format and length
of the targets. They do not isolate update count from model size and family, because both changed together.

## Not yet available, and caveats

- **Held-out is complete for all four checkpoints** (445/445 each, no duplicate rows).
- **All four checkpoints are final** (36/36 units each, 2026-10-22 09:54 UTC), including AIME 2024 and 2025.
  `generations.jsonl` and `summary.json` exist for each.
- **Hardware mixing:**
  - Base rows came from a v5p-64 (112), a v6e-8 (141) and a v6e-32 (192). SFT-618 rows came from a v6e-32 (397) and a
    v6e-8 (48).
  - The eval-runner measured that hardware alone changes some greedy outputs at near-ties: a v6e-32 and a v5p-64 give
    equal first 32 tokens on only 12/16 questions. This is per-question noise in both arms and does not favour either
    side.
  - With b = 7 against c = 104, hardware noise cannot explain the gap.
- **One sample per question, greedy.** Nothing here measures variance across samples.
- **The grader audit** covers the 4 disagreements plus string screens. It is not a manual regrade of all 445.

Reproduce (read-only, stdlib only):

```bash
python3 -I /home/rebecca/gemma4-pt98k-sft618-heldout-rollouts-20261021/analyze.py --label sft-update618 --out /home/rebecca/gemma4-pt98k-sft618-heldout-rollouts-20261021/out --samples 6
```

## Appendix

**Scored files** (sha256 prefix): `000-015` 8a5dcca68381, `016-079` 04a4ab5e81ce, `080-143` f35ffedce390,
`144-191` 0bd48392ff55, `192-255` 717c7020a7e0, `256-271` 4276ab476dee, `272-287` d7e6067fba76, `288-303` 098e2a04bc62,
`304-367` 803649a85c02, `368-431` 8e4d1d74acb7, `432-444` 9f6f5afe0aa3.

**How SFT-618 got scheduled (user-approved; queue order only, protocol unchanged):**

- **02:10 UTC:** there were 0 SFT-618 rows; SFT-618 held-out was 7th of 8 in the eval queue.
- **~02:15:** the user approved "Yes, move it up (Recommended)", putting it ahead of base AIME.
- **~02:20:** after a preemption left the eval with no slice, the user chose "SFT-618 first (Recommended)", putting it
  ahead of base held-out.
- The eval-runner session (`local_1f0e58c9…`) made both changes in `eval/queue-order.json`. This session never touched
  the supervisor or any capacity.
- **06:29:** SFT-618 started on v6e-32 `us-east5-b-v6e32-extra-20260915:0`.
- **06:43:** its 16-question inspection unit passed: 11/16 correct, 16/16 in format.
- **Slice losses:** several v6e-32 slices were preempted, and the supervisor re-placed the work.
- **12:55:** 445/445 rows were collected.
- **13:27:** base-step0 held-out reached 445/445, and the paired tables were rerun on all 445 ids.

**Rollout comparison page** (private artifact; version 5, 2026-10-22 10:00 UTC, all checkpoints final):
- Link: https://claude.ai/artifact/MgdrBohsmv2Ez5sboUSUFz
- What it shows:
  - the checkpoint progression (held-out under all four scorers, by source, and AIME, with pending cells marked);
  - a pair comparison of any two checkpoints: scores, McNemar, by source, output lengths and a map of all 445 questions;
  - a 4-checkpoint outcome table;
  - every held-out rollout for base, SFT-103, SFT-309 and SFT-618, side by side, with audit notes;
  - disclosures: hardware per row, the near-tie divergence measurement, and the full grader audit.
- Built by `artifact/build_data.py` and `artifact/template.html`. The build asserts its counts against each final
  `summary.json` and against `comparison.json`.
- Checked in Chrome on 2026-10-22, at version 3 and again at version 5: every section renders, both rollout panes load,
  and the console shows no errors.
