# Score Gap Investigation Report

## Overview

3-agent team investigation into score gaps between our eval framework and published/expected scores for three benchmarks: **mia_bench**, **mm_mt_bench**, and **mmifeval**.

**Models evaluated:**
- Qwen2.5-VL-7B (zero-shot)
- Qwen3-VL-8B (zero-shot)
- Fine-tuned Qwen3-VL Reasoning (reasoning/sampling variant)

**Reference scores**: Qwen3-VL technical report (arxiv 2511.21631, Table 4 — Alignment section) reports MIA-Bench and MM-MT-Bench scores. Third-party source llm-stats.com also confirms MM-MT-Bench scores.

---

## 1. MIA-Bench

### Score Comparisons

**Our scores (initial run → after bug fixes):**

| Model | Initial | Fixed | Delta |
|-------|---------|-------|-------|
| Qwen2.5-VL-7B | 0.6845 | **0.6925** | +0.008 |
| Qwen3-VL-8B | 0.7825 | **0.7835** | +0.001 |
| Reasoning | 0.7867 | **0.7552** | -0.031 |

**Qwen3-VL technical report (arxiv 2511.21631, Table 4):**

| Model | MIA-Bench |
|-------|-----------|
| Qwen2.5-VL-7B | 83.6 |
| Qwen3-VL-8B | 91.1 |

**Our scores vs report:**

| Model | Report | Ours (post-fix) | Gap |
|-------|--------|-----------------|-----|
| Qwen2.5-VL-7B | 83.6 | 69.25 | **-14.35** |
| Qwen3-VL-8B | 91.1 | 78.35 | **-12.75** |

**Verdict**: Consistent ~13-14 point gap traced to a critical bug in the judge prompt format. After fix, limit=15 test shows Qwen3-VL-8B at **0.94** (vs 0.69 before), closely matching the report's 91.1. Full run needed to confirm.

### Root Causes Identified

| Severity | Issue | Status |
|----------|-------|--------|
| **CRITICAL** | **Judge prompt format shows only 2 component slots regardless of actual count.** `generate_prompt()` line 273 had a hardcoded format example `score of component 1: x/2, score of component 2: y/8, total score: z/10` for ALL samples. For 3+ component samples (~67% of dataset), the judge followed the 2-slot format literally: output only 2 component scores, then computed `total score` as the sum of just those 2 — ignoring the 3rd component entirely. The judge's explanation text often acknowledged the 3rd component deserved credit, but the score line was already committed. Impact: **~+25 pts on limit=15 test (0.69→0.94)**. Fix: dynamically generate format with correct number of slots and actual weights as denominators. | **Fixed** |
| **HIGH** | **Score parser matches `component N:` in explanation text.** `process_rawscore()` regex searched the entire judge output including the explanation after the score line. When the judge discussed components in its reasoning (e.g. "component 3 should be 3/3"), the parser picked up these mentions as actual scores, producing garbage values like 0.375 (from `3/8` in format-confusion text). Fix: parse only the first sentence (score line). | **Fixed** |
| HIGH | Judge parse failures silently default to zero scores (utils.py:358-366). 34/40 zero-score samples for Qwen2.5-VL are suspicious. Estimated impact: true score ~0.744 vs reported 0.6845 (~+6 pts) | Fixed (691e693) |
| HIGH | Judge model difference: Qwen3-VL-32B (local) vs GPT-4o in Qwen report | Not fixing (by design) |
| MEDIUM | Grammar errors in judge prompt ("first second, and third component is each worth") | **Fixed** |
| MEDIUM | Judge max_tokens too low (1024) for verbose judge output | **Fixed (1024→4096)** |
| MEDIUM | `presence_penalty: 2.0` in Qwen3 configs | **Fixed (d842950)** |
| MEDIUM | `max_new_tokens: 512` in base config truncates responses | **Fixed (d842950, 512→1024)** |
| LOW | Degenerate repetition in Qwen2.5-VL-7B (model-level issue) | Not fixing |

### Corrected Finding: Thinking Tokens

The initial investigation hypothesized that Qwen3-VL-32B judge generates `<think>` tokens consuming the token budget. **This was not confirmed.** SLURM log analysis found no `<think>` tokens in any judge output. The actual root cause was the format prompt bug described above.

---

## 2. MM-MT-Bench

### Score Comparisons

**Our scores (initial run → after bug fixes):**

| Model | Macro (initial → fixed) | Micro (initial → fixed) |
|-------|------------------------|------------------------|
| Qwen2.5-VL-7B | 5.77 → **5.87** | 5.85 → **5.92** |
| Qwen3-VL-8B | 7.49 → **7.80** | 7.74 → **7.76** |
| Reasoning | 7.29 → **7.43** | 7.45 → **7.48** |

**Qwen3-VL technical report (arxiv 2511.21631, Table 4):**

| Model | Report | Ours (post-fix) | Gap |
|-------|--------|-----------------|-----|
| Qwen2.5-VL-7B | 5.9 | 5.87 | -0.03 |
| Qwen3-VL-8B | 7.7 | 7.76 | +0.06 |

Also confirmed by llm-stats.com (Qwen3-VL-8B = 7.7).

**Verdict**: Both models match the reference scores. MM-MT-Bench evaluation is working correctly.

### Root Causes Identified

| Severity | Issue | Status |
|----------|-------|--------|
| MEDIUM | Macro aggregation mixed category AND turn groups (double-counting). Impact: ~1% shift | Fixed (e16b3a9) |
| LOW | Negative scores (-1) included in micro average | Fixed (e16b3a9) |
| MEDIUM | Judge model difference: local Qwen3-VL-32B vs GPT-4o | Not fixing (by design) |
| MEDIUM | `max_new_tokens: 1024` for Qwen2.5-VL (official benchmarks use 4096) | **Fixed (d842950, 1024→4096)** |

### Corrected Finding: Multi-Turn Context

The initial investigation claimed ~25% of samples lose conversation history when using `--model vllm` (simple model). **This was incorrect.**

`--model vllm` actually routes through `chat/vllm.py` (not `simple/vllm.py`) because `lmms_eval/models/__init__.py` has `"vllm"` in `AVAILABLE_CHAT_TEMPLATE_MODELS` which is checked before `AVAILABLE_SIMPLE_MODELS`. The chat model uses `doc_to_messages()` which preserves full multi-turn conversation context. No fix needed.

---

## 3. MMIFEval

### Score Comparisons

**Our scores (initial run → after bug fixes):**

| Model | C-Level (initial → fixed) | P-Level (initial → fixed) | Overall (initial → fixed) |
|-------|--------------------------|--------------------------|--------------------------|
| Qwen2.5-VL-7B | 0.524 → **0.520** | 0.36 → **0.36** | 0.48 → **0.48** |
| Qwen3-VL-8B | 0.69 → **0.698** | 0.34 → **0.37** | 0.61 → **0.616** |
| Reasoning | 0.72 → **0.712** | 0.53 → **0.55** | 0.67 → **0.672** |

**Published references (MM-IFEngine paper, arxiv 2504.07957, Table 3):**

| Model | C-Level | P-Level | Overall |
|-------|---------|---------|---------|
| Qwen2-VL-7B-Instruct | 42.7% | 40.0% | 42.0% |
| Qwen2-VL-72B-Instruct | 53.4% | 43.0% | 50.8% |
| GPT-4o | 71.5% | 44.0% | 64.6% |

Note: Neither Qwen2.5-VL nor Qwen3-VL were evaluated in the MM-IFEval paper.

**Verdict**: Qwen2.5-VL-7B at 48% overall is higher than Qwen2-VL-7B in the paper (42%), expected for a newer model. Qwen3-VL-8B at 62% overall approaches GPT-4o (64.6%). Scores were suppressed by the bad post_prompt issue.

### Root Causes Identified

| Severity | Issue | Status |
|----------|-------|--------|
| CRITICAL | `post_prompt` tells model to "Answer with a single word" — contradicts instruction-following task | **Fixed (d842950)** |
| HIGH | `max_new_tokens: 16` in Qwen2.5-VL config (far too low) | Fixed (e16b3a9, 16→1024) |
| MEDIUM | `\boxed{}` not stripped for constraint checking (40.7% of reasoning predictions affected) | Fixed (e16b3a9) |
| MEDIUM | `presence_penalty: 2.0` in Qwen3 configs | **Fixed (d842950, 2.0→0)** |
| LOW | Judge model difference | Not fixing (by design) |

---

## Summary of All Bugs Found and Fixed

| # | Severity | Benchmark | Bug | Commit |
|---|----------|-----------|-----|--------|
| 1 | **CRITICAL** | **mia_bench** | **Judge prompt format hardcoded 2 component slots (`x/2, y/8`) for all samples. For 3+ component samples (~67%), judge output only 2 scores and computed total from those 2 only, ignoring remaining components. Fix: dynamic format with correct count and actual weights. Est. impact: +25 pts on limit=15 test** | **Pending commit** |
| 1b | **HIGH** | **mia_bench** | **Score parser (`process_rawscore`) searched entire judge output including explanation text, picking up garbage `component N:` matches (e.g. `3/8` → 0.375). Fix: parse only first sentence (score line).** | **Pending commit** |
| 2 | HIGH | mia_bench | Judge parse failures default to zero scores | 691e693 |
| 3 | HIGH | mmifeval | `max_new_tokens: 16` in Qwen2.5 config | e16b3a9 |
| 4 | CRITICAL | mmifeval | Wrong `post_prompt` ("Answer with a single word") | d842950 |
| 5 | MEDIUM | mmifeval | `\boxed{}` not stripped for constraint checking | e16b3a9 |
| 6 | MEDIUM | mm_mt_bench | Macro aggregation mixes categories + turns | e16b3a9 |
| 7 | MEDIUM | mm_mt_bench | -1 scores included in micro average | e16b3a9 |
| 8 | MEDIUM | all Qwen3 _zs | `presence_penalty: 2.0` suppresses repetition | d842950 |
| 9 | MEDIUM | mm_mt_bench | `max_new_tokens: 1024` (should be 4096) for Qwen2.5 | d842950 |
| 10 | MEDIUM | mia_bench | `max_new_tokens: 512` (should be 1024) base config | d842950 |
| 11 | MEDIUM | eval_model.sh | Judge `max_model_len` default 18384→32768 | d842950 |

## NOT Bugs (Corrected Findings)

| Claim | Finding |
|-------|---------|
| mm_mt_bench multi-turn context loss (~25% samples) | **FALSE ALARM.** `--model vllm` routes through `chat/vllm.py` via `AVAILABLE_CHAT_TEMPLATE_MODELS` lookup. `doc_to_messages()` is used, full conversation preserved. |
| Qwen2.5-VL mm_mt_bench "expected ~6.5-7" | **Corrected.** Qwen3-VL report Table 4 shows Qwen2.5-VL-7B MM-MT-Bench = 5.9, matching our 5.87. The earlier "6.5-7" estimate was derived from the false multi-turn context loss assumption. |
| Judge thinking tokens consume token budget | **NOT CONFIRMED.** SLURM log search found zero `<think>` tokens in judge output. MMIFEval judge outputs in logs show clean structured text. The actual MIA-Bench root cause was the format prompt bug (hardcoded 2-slot format). |

## Remaining Known Limitations

- **Judge model difference**: Using local Qwen3-VL-32B instead of GPT-4o shifts absolute scores across all benchmarks. Not planned to change.
- **`_cot` config `presence_penalty`**: Left at current values (different eval mode).
- **`_direct_answer` configs `max_new_tokens: 16`**: Intentional for short-answer variants.
