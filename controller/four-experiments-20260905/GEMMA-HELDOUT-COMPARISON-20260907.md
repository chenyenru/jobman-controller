# Gemma 3 1B: PostTraining9.8k SFT versus base

Analyzed 2026-09-07. Existing completed results only; no evaluation reran.

## Main result

The SFT checkpoint is **not worse than base in this matched sampled-k=1 evaluation**, but neither result demonstrates useful mathematical accuracy. Automated answer matches are 2/445 for SFT and 1/445 for base. One extra match is too little evidence to establish an improvement, especially given visibly degraded responses and permissive answer extraction.

| Metric | Base | SFT (step 50) |
|---|---:|---:|
| Automated correct answers | 1/445 (0.225%) | 2/445 (0.449%) |
| Parse success | 223/445 (50.11%) | 324/445 (72.81%) |
| Median generated tokens | 147 | 875 |
| Mean generated tokens | 376.29 | 2,745.42 |
| 90th percentile tokens (lower order statistic) | 828 | 8,757 |
| 95th percentile tokens (lower order statistic) | 1,410 | 14,096 |
| Total generated tokens | 167,449 | 1,221,714 |
| Length-limit stops | 0 | 20 (4.49%) |
| Responses containing `<think>` | 0 | 439 |
| Responses containing `\boxed` | 3 | 192 |

SFT produces **7.30 times as many tokens on average**, not less decoding. Its response is longer on 377/445 paired problems (84.72%); median paired increase is 641 tokens. More output and recognizable reasoning/answer markers do not establish better reasoning. Inspected responses include repetition, language mixing, malformed mathematics, and off-topic continuations.

## Matched protocol

Base: `google/gemma-3-1b-pt`, revision `fcf18a2a879aab110ca39f8bffbccd5d49d8eb29`, step 0.

SFT: `dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT`, revision `13b2989cfe25464d0117d45b6980a166c69d2560`, step 50, recorded learning rate 2.5e-5, replica 1.

All 445 IDs, problem texts, gold answers, and prompt token counts match exactly. Both manifests identify the same held-out parquet SHA-256 `be5dfae05b69d056c857add6fa3a416e15e7bbe90f7a8a15699fb29466d9e8e1`, ID hash, and logical data hash. Generation-file hashes match their manifests and metrics. Both use the same legacy generator hash and answer evaluator hash. The launcher explicitly supplies the SFT tokenizer to the base evaluation, matching the SFT evaluation tokenizer.

Shared settings: k=1, sampled decoding, seed 1234, temperature 1.0, top-p 1.0, top-k 0, repetition penalty 1.1, maximum output 16,384 tokens, model length 32,768, request batch 32, max sequences 8, batched-token limit 1,024, mesh `[1,8,1,1,1]`, stop-token IDs `[106]`. Identical seed/config does not imply identical stochastic trajectories across two different models. These results characterize this protocol, not optimal base-model prompting or other temperatures.

## Dataset breakdown and pairing

| Held-out source | Examples | Base correct | SFT correct | Base parsed | SFT parsed |
|---|---:|---:|---:|---:|---:|
| MATH | 244 | 0 | 0 | 113 | 180 |
| Numina Olympiads Ref | 26 | 0 | 0 | 17 | 19 |
| OlymMath | 7 | 0 | 0 | 6 | 4 |
| OlympiadBench | 34 | 0 | 0 | 15 | 27 |
| Omni-MATH | 134 | 1 | 2 | 72 | 94 |

Paired correctness: both wrong 443, both scored correct 1 (`omni_math:3006`), SFT-only correct 1 (`omni_math:946`), base-only correct 0. A two-sided exact McNemar test with only one discordant pair has p=1.0; the observed one-example gain is not persuasive evidence of a population improvement.

Paired parsing: both parsed 164, SFT-only parsed 160, base-only parsed 59, neither parsed 62. Parse success means the extractor found an answer candidate, not that the answer or reasoning is valid.

## What the responses look like

Same example `math:train_algebra_100`: asks for the largest possible band size under two rectangular arrangements; gold answer 98.

Base opening:

> For the sequence s=s (i+ 4).Write an algebraically solvable recurrence equation. disertai jawaban dalam bentuk simbol (symbol only), rumus matematika dan algoritma if-else statement.

It subsequently changes to unrelated statistics and climate text.

SFT opening:

> `<think>`
> Here's my analysis:
> To find the minimum number of digits required to form a rectangle with side length \( r \) such that \( m \) parts each other ...

It then degenerates into repeated numeric fragments such as `1-1-1-1-1-3` and mixed-language fragments. Both are scored incorrect. This example is illustrative, not a systematic human quality rating of all 445 outputs.

## Scorer caveat

The reported correct counts are **answer-equivalence matches, not human-validated solutions**. The sole base match (`omni_math:3006`, gold 6) comes from a malformed last line beginning `6-सвай/1 ...`; its stored normalized answer remains malformed, not simply `6`. SFT's same-example extracted answer is exactly `6`, but inspected surrounding reasoning is incoherent. The SFT-only match (`omni_math:946`, gold 1) has an extracted candidate beginning `$\dfrac 2 {4^{2gf}}=1$, the square root of a thing ...`, rather than a clean final answer. These deserve parser audit before interpreting the one-answer increase as capability gain. Incoherent reasoning alone does not prove a final numeric answer is wrong.

Exact evaluated source is `/home/rebecca/repo/AfterPretraining/data/answers.py`, SHA-256 `fe6cb885ce4857bd5c5b91dd404319bba1f33b9c8e7aa585f03143dd39555909`, matching both checkpoint provenance records. `extract_final_answer` accepts short digit-containing last lines and text after “therefore/thus/hence”; `_math_verify` wraps the resulting candidate in dollar delimiters and lets Math-Verify parse mathematical content, then compares parsed expressions. A read-only replay in the original evaluator environment confirmed the malformed base candidate parses to numeric 6 and the malformed SFT-only candidate parses to numeric 1; `_math_verify` returns true for each. The SFT shared match parses to 6. Thus parse success and subsequent equivalence need not validate the whole candidate text or derivation. This demonstrates permissive numeric extraction, not a completed proof-quality assessment. No scorer or published metric was modified by this analysis.

## Reproduction and artifacts

Run `python3 /home/rebecca/controller/four-experiments-20260905/analyze_gemma_heldout.py` for the JSON summary. It validates artifact generation hashes, sample identities, shared settings, prompt lengths, scored response identity, and metric counts before comparing.

Local immutable artifact directories:

- `/home/rebecca/.local/state/jobman/external-artifacts/gemma3-base-heldout-sampled-k1-20260907/completed-standalone/`
- `/home/rebecca/.local/state/jobman/external-artifacts/gemma98k-heldout-sampled-k1-13b2989/completed-standalone/`

Each contains original provenance, generation manifest, metrics, generations JSONL, scored parquet, plus a JSON rendering of scored parquet for stdlib-only analysis. SFT artifacts and JSON renderings were read from completed TPU-local outputs after checking controller and source are in us-east5; no model/data payload crossed regions or cloud-storage writes/listings were used. The collector is `collect_gemma_sft_analysis.py`.

This comparison does not diagnose whether poor output originates in training, checkpoint conversion, tokenizer/template compatibility, or inference implementation. A controlled runtime/checkpoint sanity check is the appropriate next diagnostic before changing training based on these tiny accuracy counts.
