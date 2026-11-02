---
pretty_name: PostTraining9.8k
task_categories:
- text-generation
language:
- en
configs:
- config_name: default
  data_files:
  - split: train
    path: train-00000-of-00001.parquet
---

# PostTraining9.8k

PostTraining9.8k is a private, 9,888-row mathematical reasoning SFT dataset.
Each row pairs a canonical problem and trusted gold answer with a verified
teacher-generated worked solution in `<think>...</think>` training format.
The exact assistant-target contract is
`<think>worked solution</think>\n\boxed{answer}`; no `<answer>` wrapper is used.

## What changed from PostTraining8.8K

- Cleaned the original pool and retained 8,194 training rows after quarantine.
- Corrected all 4,869 original `sxiong/MATH-trajectory` targets to use its
  polished visible `content` field instead of concatenating
  `reasoning_content` with `content`.
- Added 1,694 easier MATH examples whose released DeepSeek-R1 visible solution
  passed structural and gold-answer checks.
- Reduced the MATH target median from 2,418 to 411 approximate tokens and its
  p90 from 6,669 to 666.
- Preserved historical artifacts separately; this repository contains the new
  9,888-row training set only.

## Composition

| Source family | Rows |
| --- | ---: |
| MATH levels 3–5 | 4,545 |
| Omni-MATH | 2,539 |
| Easier MATH levels 1–2 | 1,694 |
| OlympiadBench | 594 |
| Numina olympiads_ref | 379 |
| OlymMATH | 137 |

## Verification

- 9,888/9,888 rows have a nonempty teacher worked solution and gold answer.
- 9,885 assembled targets pass automatic final-answer equivalence; three
  documented formatting or accepted-alternative cases were manually confirmed.
- Ten content-level edge cases received manual review in total, including seven
  multi-answer MATH solutions.
- No tool trace or truncation marker was detected.
- 9,751 rows have a separate benchmark-supplied reference solution. The 137
  OlymMATH rows have gold answers and verified teacher solutions but no separate
  reference-solution field.

Final-answer equivalence confirms that the worked solution reaches an accepted
answer. It does not prove every intermediate sentence or algebraic step.

## Important fields

| Field | Meaning |
| --- | --- |
| `problem` | Canonical problem statement |
| `reference_answer` | Trusted benchmark gold answer |
| `reference_solution` | Independent benchmark solution when available |
| `canonical_reasoning` | Teacher-generated visible worked solution |
| `cot` | Complete formatted assistant training target |
| `messages` | User/assistant chat representation |
| `cot_teacher`, `cot_source` | Teacher and trajectory provenance |
| `answer_verification` | Verification route for the selected target |

See `manifest.json` and `verification-audit.json` for counts, hashes, and the
documented manual-review cases.


## Visible-response correction

The current release also removes hidden or exploratory reasoning from 1,348
non-MATH targets. Omni-MATH/SimpleScaling rows use `attempt` rather than
`thinking_trajectories`; Numina Olympiads and OlymMATH rows use only the
visible response after `</think>`. Every replacement retains the previously
verified final boxed answer. See `reasoning-field-correction.json`.
