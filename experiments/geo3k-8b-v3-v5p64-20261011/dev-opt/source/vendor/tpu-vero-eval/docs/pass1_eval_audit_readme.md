# Pass@1 Eval Audit README

This note records the issues found during the June 2026 pass@1 TPU evaluation
audit for Qwen3-VL and Vero models, plus the corresponding fixes that were
implemented in this repo.

The affected run outputs are under:

```text
/home/rebecca/lmms_eval
```

The main eval repo is:

```text
/home/rebecca/repo/tpu-vero-eval
```

## Summary
fixed evaluation plumbing issues:

- RealWorldQA thinking outputs needed final-answer extraction.
Qwen3-VL-Thinking RealWorldQA: 0.401 -> 0.669 after rescore
Qwen3-VL-Instruct RealWorldQA: 0.669 -> 0.671 after rescore

- MMMU-Pro Vision answer parsing was too brittle for some Qwen3-Instruct
  responses.
The MMMU-Pro Vision parser was too brittle for responses that clearly stated a
final option letter in formats the old parser did not prioritize correctly.

This most strongly affected Qwen3-VL-Instruct:
```text
Qwen3-VL-Instruct MMMU-Pro Vision: 0.246 -> 0.477 after parser repair/rescore
Qwen3-VL-Thinking MMMU-Pro Vision: 0.508 -> 0.524 after parser repair/rescore
Vero-8I MMMU-Pro Vision: 0.5249 -> 0.5254 with patched parser
```

- MMMU-Pro Vision prompt configs for some models did not inject the text
  question/options.
MMMU Pro Vision Vero-8I: 0.525 -> 0.553
- CV-Bench and VSTAR shard merges initially missed nested per-sample metrics.

## RealWorldQA

### Issue

Qwen3-VL-Thinking responses often include reasoning before the final answer. The
original saved score path did not reliably extract the final answer from those
thinking outputs.

Separately, the Qwen3 RealWorldQA prompt asked for an option letter even though
RealWorldQA includes open-ended, yes/no, numeric, and color answers as well as
multiple-choice-like questions.

### Impact

The original Qwen3-VL-Thinking RealWorldQA score was severely undercounted:

```text
Qwen3-VL-Thinking RealWorldQA: 0.401 -> 0.669 after rescore
```

Qwen3-VL-Instruct changed only slightly:

```text
Qwen3-VL-Instruct RealWorldQA: 0.669 -> 0.671 after rescore
```

The remaining RealWorldQA errors after rescoring are mostly genuine visual,
counting, direction, or object-recognition misses rather than obvious parsing
failures.

### Examples

Final-answer extraction fixed examples where the raw thinking response contained
the answer, but the stored `exact_match` was still `0.0`:

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_thinking_realworldqa_pass1_20260611T122705Z/t1v-n-7ba800a2-w-0/20260611_202734_samples_realworldqa_qwen3_thinking_zs.jsonl:6
doc_id: 20
question: Is the ground wet? Answer yes or no.
target: No
old exact_match: 0.0
raw response excerpt: "The road looks dry ... So answer no ... no"
rescored final answer: no
```

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_thinking_realworldqa_pass1_20260611T122705Z/t1v-n-7ba800a2-w-0/20260611_202734_samples_realworldqa_qwen3_thinking_zs.jsonl:7
doc_id: 24
question: What color is the nearest set of traffic lights in this scene?
target: Red
old exact_match: 0.0
raw response excerpt: "The red light is there. So the color is red"
rescored final answer: red
```

The same saved samples also show prompt contamination from the old config. Even
open-ended questions had an extra option-letter instruction appended:

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_thinking_realworldqa_pass1_20260611T122705Z/t1v-n-7ba800a2-w-0/20260611_202734_samples_realworldqa_qwen3_thinking_zs.jsonl:8
doc_id: 28
input excerpt:
  How many pedestrians are there in the image?
  Please answer directly with a single word or number.
  Please answer with the option letter from the options above.
target: 1
old exact_match: 0.0
rescored final answer: 1
```

### Fixes

Future prompt configs were updated to ask for a direct answer instead of always
asking for an option letter:

```text
lmms_eval/tasks/realworldqa/realworldqa_qwen3_zs.yaml
lmms_eval/tasks/realworldqa/realworldqa_qwen3_thinking_zs.yaml
```

Existing affected runs can be rescored without rerunning generation using:

```text
tools/rescore_pass1_bad_parsing.py
```

That script reads saved sample JSONLs, applies final-answer extraction, and
rewrites corrected `merged_results.json` files for known affected pass@1 runs.

### Caveat

The existing Qwen3 RealWorldQA generations were produced with the old prompt, so
rescoring fixes the metric but does not remove prompt contamination from the
generated outputs. A clean comparison should rerun RealWorldQA with the patched
prompt configs.

## MMMU-Pro Vision

### Issue 1: Multiple-Choice Parsing

The MMMU-Pro Vision parser was too brittle for responses that clearly stated a
final option letter in formats the old parser did not prioritize correctly.

### Impact

This most strongly affected Qwen3-VL-Instruct:

```text
Qwen3-VL-Instruct MMMU-Pro Vision: 0.246 -> 0.477 after parser repair/rescore
Qwen3-VL-Thinking MMMU-Pro Vision: 0.508 -> 0.524 after parser repair/rescore
Vero-8I MMMU-Pro Vision: 0.5249 -> 0.5254 with patched parser
```

For Vero-8I, parsing was not the main explanation for underperformance.

### Examples

These saved Qwen3-VL-Instruct rows had clear option-letter answers, but the old
parser selected the wrong option:

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass1_20260610T223920Z/t1v-n-7ba800a2-w-0/20260611_063949_samples_mmmu_pro_vision_qwen3_zs.jsonl:1
doc_id: 0
target: B
raw response excerpt: "The correct answer is (B) The spread of pathogens across the Silk Road."
old parsed_pred: C
patched parsed_pred: B
old individual_score: 0.0
```

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass1_20260610T223920Z/t1v-n-7ba800a2-w-0/20260611_063949_samples_mmmu_pro_vision_qwen3_zs.jsonl:2
doc_id: 4
target: I
raw response: "(I) Artistic media"
old parsed_pred: A
patched parsed_pred: I
old individual_score: 0.0
```

For comparison, a Vero-8I row from the old run parsed correctly already, which
is why parser repair barely moved Vero-8I MMMU-Pro Vision:

```text
path: /home/rebecca/lmms_eval/vero_8i_mmmu_pro_vision_pass1_20260611T152701Z/t1v-n-7ba800a2-w-0/20260611_232734_samples_mmmu_pro_vision_reasoning.jsonl:1
doc_id: 0
target: B
old parsed_pred: B
patched parsed_pred: B
old individual_score: 1.0
```

### Fix

The parser in the following file was updated:

```text
lmms_eval/tasks/mmmu_pro/utils.py
```

The fix adds explicit option-letter extraction and corrects candidate ordering so
that clear final option-letter answers are preferred.

Existing affected runs can be rescored with:

```text
tools/rescore_pass1_bad_parsing.py
```

### Issue 2: Standard Text Helper Was Invalid For Vision-Only Docs

Several MMMU-Pro Vision configs used a static text prompt such as:

```text
Solve this math problem. Your final answer should be the option letter from the given choices.
```

The saved `input` field therefore did not include the dataset question or option
text. For `dataset_name: vision`, this can be expected: some examples are
vision-only and render the whole question/options into the image.

Audit result from saved samples:

```text
static_inputs=1730
inputs_with_options=0
```

Example saved rows showing the static prompt:

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass1_20260610T223920Z/t1v-n-7ba800a2-w-0/20260611_063949_samples_mmmu_pro_vision_qwen3_zs.jsonl:1
input: "Please answer with the option letter from the given choices."
```

```text
path: /home/rebecca/lmms_eval/vero_8i_mmmu_pro_vision_pass1_20260611T152701Z/t1v-n-7ba800a2-w-0/20260611_232734_samples_mmmu_pro_vision_reasoning.jsonl:1
input: "Solve this math problem. Your final answer should be the option letter from the given choices."
```

Neither saved `input` contains the dataset question or the option list. The first
attempted patch changed the vision configs to use the standard
`utils.mmmu_pro_doc_to_text`, which constructs:

```text
<dataset question>
A. <option text>
B. <option text>
...

<post_prompt>
```

That was too aggressive for `dataset_name: vision`: when `TaskObj` constructed
the task, the first document could be image-only, so `mmmu_pro_doc_to_text`
raised:

```text
UnboundLocalError: cannot access local variable 'question' where it is not associated with a value
```

### Fix

The affected configs now use:

```text
doc_to_text: !function utils.mmmu_pro_vision_doc_to_text
```

The new helper uses the full question/options prompt only when those fields are
present. For image-only docs, it returns
`lmms_eval_specific_kwargs.default.post_prompt`, preserving the static
instruction because the choices are already in the rendered image.

Patched files:

```text
lmms_eval/tasks/mmmu_pro/mmmu_pro_vision_qwen3_zs.yaml
lmms_eval/tasks/mmmu_pro/mmmu_pro_vision_qwen3_thinking_zs.yaml
lmms_eval/tasks/mmmu_pro/mmmu_pro_vision_reasoning.yaml
lmms_eval/tasks/mmmu_pro/mmmu_pro_vision_reasoning_samplingq3.yaml
```

### Follow-Up Run

Because the completed Vero-8I MMMU-Pro Vision run finished before this prompt
fix, its current score should be treated as a pre-fix result.

A patched Vero-8I MMMU-Pro Vision rerun has been queued:

```text
tmux session: vero8i_mmmu_patched_pass1
queue log: /home/rebecca/lmms_eval/vero8i_mmmu_patched_pass1_queue_20260611T210035Z.log
script: /home/rebecca/repo/tpu-vero-eval/run_vero8i_mmmu_patched_pass1.sh
```

The script waits for the existing `vero8i_remaining_pass1` queue to finish, then
waits for TPU idle before launching the patched MMMU-Pro Vision run.

## ChartQA

### Issue Checked

Qwen3-VL-Instruct appeared weaker than Vero-8I on ChartQA. The audit checked
whether this was caused by a relaxed numeric/string scorer mismatch.

### Finding

No scoring bug was found. Recomputing stored ChartQA metrics with the same
final-answer extraction plus `relaxed_correctness` path exactly reproduced the
stored scores for:

```text
Qwen3-VL-Instruct
Qwen3-VL-Thinking
Vero-8I
```

### Diagnosis

Qwen3-VL-Instruct underperformance is concentrated on human-authored ChartQA
questions, especially numeric chart-reading and calculation questions.

Observed split metrics:

```text
Qwen3-VL-Instruct ChartQA human:    0.742
Qwen3-VL-Instruct ChartQA augmented: 0.943
Vero-8I ChartQA human:              0.885
Vero-8I ChartQA augmented:           0.938
```

So Qwen3-VL-Instruct is slightly better than Vero-8I on augmented ChartQA, but
substantially worse on the human split.

### Examples

The following matching doc shows Qwen3-VL-Instruct missing a human-split count
question while Vero-8I answers correctly:

```text
Qwen3-VL-Instruct path:
/home/rebecca/lmms_eval/qwen3vl8b_instruct_chartqa_pass1_20260610T215451Z/t1v-n-7ba800a2-w-0/20260611_055520_samples_chartqa_qwen3vl_zs.jsonl:1
doc_id: 0
question: How many food item is shown in the bar graph?
target: 14
prediction: 13
relaxed_overall: 0.0
relaxed_human_split: 0.0
```

```text
Vero-8I path:
/home/rebecca/lmms_eval/vero_8i_chartqa_pass1_20260611T141738Z/t1v-n-7ba800a2-w-0/20260611_221807_samples_chartqa_reasoning.jsonl:1
doc_id: 0
question: How many food item is shown in the bar graph?
target: 14
prediction excerpt: "The bar graph lists food commodities ... The items are: Lamb, Corn, Barley..."
relaxed_overall: 1.0
relaxed_human_split: 1.0
```

Other Qwen3-VL-Instruct human-split numeric misses found in the same run:

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_instruct_chartqa_pass1_20260610T215451Z/t1v-n-7ba800a2-w-0/20260611_055520_samples_chartqa_qwen3vl_zs.jsonl:31
doc_id: 120
question: What is the value of the largest grey bar?
target: 0.3
prediction: 46
relaxed_overall: 0.0
```

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_instruct_chartqa_pass1_20260610T215451Z/t1v-n-7ba800a2-w-2/20260611_055520_samples_chartqa_qwen3vl_zs.jsonl:202
doc_id: 806
question: Count how many blue bars in the chart ?
target: 8
prediction: 7
relaxed_overall: 0.0
```

### Fix

No ChartQA scoring fix was needed for pass@1. The current scorer path is:

```text
lmms_eval/tasks/chartqa/utils.py
```

## CV-Bench And VSTAR Merge

### Issue

Some sharded TPU runs wrote valid per-sample JSONLs, but `merged_results.json`
was `{}` because the merge script only averaged top-level numeric sample fields.

CV-Bench and VSTAR store their useful per-sample scores inside nested metric
dictionaries, for example:

```text
sample["cv_bench_acc"]["is_correct"]
sample["vstar_overall_acc"]["score"]
```

Concrete saved sample examples:

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_instruct_cv_bench_pass1_20260610T205953Z/t1v-n-7ba800a2-w-0/20260611_050022_samples_cv_bench_qwen3_zs.jsonl:1
metric field:
  "cv_bench_acc": {
    "pred_parsed": "C",
    "pred": "(C) 1",
    "is_correct": true
  }
merge value:
  cv_bench_acc = 1.0
```

```text
path: /home/rebecca/lmms_eval/qwen3vl8b_thinking_vstar_bench_pass1_20260611T120007Z/t1v-n-7ba800a2-w-0/20260611_200037_samples_vstar_bench_qwen3vl_thinking_zs.jsonl:1
metric fields:
  "vstar_overall_acc": {
    "category": "direct_attributes",
    "score": 1.0,
    "prediction": "A",
    "ground_truth": "A"
  }
  "vstar_direct_attributes_acc": {
    "score": 1.0
  }
merge values:
  vstar_overall_acc = 1.0
  vstar_direct_attributes_acc = 1.0
```

### Impact

The affected merged result files were empty for CV-Bench and VSTAR until the
merge script learned how to extract nested metric values.

### Fix

The merge helper was updated:

```text
tools/merge_shards.py
```

It now preserves the old top-level numeric metric behavior and also extracts
known nested metrics:

```text
cv_bench_acc.is_correct
vstar_overall_acc.score
vstar_direct_attributes_acc.score
vstar_relative_position_acc.score
```

After rerunning `merge_shards.py`, CV-Bench and VSTAR merged results now contain
valid `n_samples`, `n_hosts`, and metric values.

## Summary CSV

The current successful-run summary CSV is:

```text
/home/rebecca/lmms_eval/pass1_succeeded_merged_results.csv
```

It is generated from repaired `merged_results.json` files using:

```text
tools/parse_pass1_merged_relaxed_results.py
```

Regeneration command:

```bash
/home/rebecca/.venvs/qwen3vl-grpo-vllm/bin/python \
  /home/rebecca/repo/tpu-vero-eval/tools/parse_pass1_merged_relaxed_results.py \
  --mode all-successful \
  --output /home/rebecca/lmms_eval/pass1_succeeded_merged_results.csv
```

## Operational Notes

- Do not rerun `tools/merge_shards.py` on old RealWorldQA/MMMU runs after
  rescoring unless you also rerun `tools/rescore_pass1_bad_parsing.py`; otherwise
  stale per-sample metrics can overwrite corrected merged scores.
- For future RealWorldQA and MMMU-Pro Vision comparisons, prefer fresh
  generation with the patched task configs rather than relying only on rescoring.
- The Vero-8I patched MMMU-Pro Vision rerun should supersede the pre-fix
  Vero-8I MMMU-Pro Vision row once it completes and is merged.
