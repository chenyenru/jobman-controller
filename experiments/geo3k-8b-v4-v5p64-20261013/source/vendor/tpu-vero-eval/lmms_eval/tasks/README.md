# Evaluation Tasks

## Task YAML Variants (Short Notes)

- `<task>_reasoning.yaml`: reasoning-friendly generation settings without extra pre/post prompts.
- `<task>_reasoning_samplingq3.yaml`: Qwen3 sampling settings (longer generation, higher temperature/top_p/top_k).
- `<task>_qwen25_zs.yaml`: Qwen2.5VL zero-shot template (short, deterministic; qwen25 prompt style).
- `<task>_qwen3_zs.yaml`: Qwen3VL zero-shot template (sampling config; qwen3 prompt style).
- `<task>_qwen3_thinking_zs.yaml`: Qwen3VL thinking zero-shot with longer thinking budget.

Notes:
- BBox tasks keep their JSON format in task-specific `doc_to_text` helpers; qwen3 variants use rel1000 when specified.

### Detailed Parameters (Current Defaults)

- `_reasoning.yaml`
  - `generation_kwargs`: `max_new_tokens: 16384`, `temperature: 0.6`, `do_sample: True`
  - Prompts: `pre_prompt`/`post_prompt` empty; task `doc_to_text` handles formatting (bbox JSON, etc).
- `_reasoning_samplingq3.yaml`
  - `generation_kwargs`: `max_new_tokens: 32768`, `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `presence_penalty: 1.5`, `do_sample: True`
  - Prompts: empty unless task-specific `doc_to_text`; intended for Qwen3 sampling.
- `_qwen25_zs.yaml`
  - `generation_kwargs`: `max_new_tokens: 16` for counting tasks, `1024` for non-counting; `temperature: 0`, `do_sample: False`
  - ScreenSpot adds `until: "ASSISTANT:"`.
  - Prompts: follow task templates (numeric-only for counting, option-letter for MCQ, JSON for bbox, visual search prompt for VisualProbe).
- `_qwen3_zs.yaml`
  - `generation_kwargs`: `max_new_tokens: 1024` for counting tasks, `16384` for non-counting tasks; `temperature: 1.0`, `top_p: 1.0`, `top_k: 40`, `presence_penalty: 2.0`, `do_sample: True`
  - ScreenSpot adds `until: "ASSISTANT:"`; bbox tasks use rel1000 `doc_to_text`/`process_docs` and keep pre/post empty.
  - Prompts: follow qwen3 template wording (e.g., “Please select the correct answer from the options above.” for MCQ).
- `_qwen3_thinking_zs.yaml`
  - `generation_kwargs`: `max_new_tokens: 16384` (all tasks), `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `presence_penalty: 1.5`, `do_sample: True`
  - Prompts: same conventions as `_qwen3_zs.yaml` with a longer thinking budget.

## Evaluation Feature `pass@k` : 

### TL;DR & User Guide

We implemented a non-invasive `pass@k` evaluation feature for `lmms-eval` by dynamically generating YAML configuration files, and avoiding modifications to the core framework to the greatest extent possible.

1.  **Problem**: `lmms-eval`'s base, `lm-eval-harness`, has native support for `pass@k` evaluation, which involves generating `k` samples for a single query to calculate success rates. However, this feature was not widely utilized in `lmms-eval`. Therefore, a minor bug fix was applied to the codebase in `api/task.py`.
2.  **Solution**: We created a Python script (`task_passk_yaml_from_jinja2.py`) that automatically generates a specialized `pass@k` YAML file (e.g., `chartqa_lite_cot_pass@64.yaml`) based on a base task (e.g., `chartqa_lite`) and a specified `k` value from `jinja/base.yaml.j2`.
3.  **YAML Core**: The generated YAML file includes `repeats: k`. This setting instructs the framework to repeat each sample in the dataset `k` times, effectively making `k` independent requests for the same prompt. Then, based on the `pass@k` formula, it provides values for `pass@3`, `pass@5`, etc.
4.  **Custom Metric**: To process the `k` repeated outputs and compute the `pass@k` metric, we use a custom post-processing function. This is defined in a `utils_passk.py` helper file placed within each task's subdirectory. The YAML file points to this function via the `custom_function` key (e.g., `custom_function: chartqa.utils_passk.process_results`).
5.  **Automation**: The process is automated via our main execution script (`eval_model.sh`). Before running an evaluation, the script checks if the required `pass@k` YAML exists. If not, it calls the `.py` script to create it on the fly, making the entire workflow seamless for the user. The ultimate goal is for users to be able to simply append `_pass@k` to their task name without needing to interact with these design details.
6.  **Current Status**: The custom `pass@k` utility functions (`utils_passk.py`) have been implemented for the **`chartqa`** and **`chartqa_pro`** tasks. Support for other tasks is a work in progress.

**The result**: Users can now run `pass@k` evaluations simply by specifying a task name in the format `{base_name}_{strategy}_pass@{k}` (e.g., `chartqa_lite_cot_pass@64`), with the system automatically handling all the necessary setup.

---

### User Guide: How to Run and Extend `pass@k` Evaluations

This guide explains how to use, troubleshoot, and extend the `pass@k` evaluation system.

#### 1. Running a `pass@k` Evaluation

To run a `pass@k` evaluation, specify a task name in the following format in your execution script.

**Format**: `{base_name}_{strategy}_pass@{k}`
*   `{base_name}`: The base task name (e.g., `chartqa`, `chartqa_lite`).
*   `{strategy}`: The generation strategy, currently `cot` or `direct_answer`.
*   `{k}`: The number of samples to generate for the `pass@k` metric.

**Example**:
To run a `pass@64` evaluation on the `chartqa_lite` task using the `cot` strategy:

In your `eval_model.sh` script, set the `TASKS` variable:
```bash
# In eval_model.sh
TASKS="chartqa_lite_cot_pass@64"

# Then, run the script as usual
./examples/eval_model.sh
```
What happens behind the scenes:

1. The script parses the task name chartqa_lite_cot_pass@64.
2. It checks if the file lmms_eval/tasks/chartqa/chartqa_lite_cot_pass@64.yaml exists.
3. If not, it calls task_passk_yaml_from_jinja2.py with the correct parameters (--base "chartqa_lite", --strategy "cot", --k "64") to generate it.
4. Finally, it launches lmms-eval with --tasks chartqa_lite_cot_pass@64 to run the evaluation.

### 2. Adding pass@k Support for a New Task
To enable pass@k for a new base task (e.g., new_task), follow these steps.

#### Steps:

1. Create utils_passk.py:

> Copy the existing utils_passk.py from a supported task directory (like chartqa) to the new task's directory:
> Open the new lmms_eval/tasks/new_task/utils_passk.py and modify the check function inside pass_at_k. This function defines the logic for determining if a single response is "correct" for new_task.
>The generator script uses the base YAML file as a template. Make sure lmms_eval/tasks/new_task/new_task.yaml exists and is correctly formatted.

You can now use the new pass@k task in eval_model.sh:
```bash
TASKS="new_task_cot_pass@10"
```

1. Troubleshooting
If you encounter a Task not found error, follow these diagnostic steps:

1. Check Task Name: Ensure the name strictly follows the {base_name}_{strategy}_pass@{k} format. The strategy part must contain either cot or direct_answer.

2. Check eval_model.sh: Confirm you are using the latest version of the script with the correct logic for parsing task names.

3. Run Diagnostic Command: Use lmms-eval's --task_list command to see all tasks it recognizes. This helps isolate whether the issue is with file discovery or YAML parsing.

```bash
# Replace the path with your actual tasks directory
lmms_eval --task_list --include_path /path/to/your/lmms_eval/tasks | grep "your_task_name"
```

4. If the task appears in the list, the YAML file is valid. The problem is likely how the --tasks argument is being passed in eval_model.sh.

5. If the task does not appear, the YAML file may have a syntax error, incorrect permissions, or is not visible to the process (e.g., due to NFS caching).
Inspect the Generated YAML:

6. Manually open an auto-generated YAML file (e.g., chartqa_lite_cot_pass@64.yaml).
Verify that the task: field value exactly matches the filename (without the .yaml extension).
7. Confirm that repeats: matches the number after the @ symbol.
8. Check that custom_function: points to the correct utility script path (e.g., chartqa.utils_passk.process_results).

---

## Task Sample Counts (from recent SLURM logs)

Counts below are from `slurm/output/output_3866083.log` and `slurm/output/output_3866084.log` using `qwen3vl_thinking_zs`. Per your note, these are the same for the qwen25 variants.

TASKS="aerialvg_bbox_qwen25vl_zs,screenspot_point_in_box_qwen25vl_zs,screenspotpro_point_in_box_qwen25vl_zs,ref_l4_bbox_qwen25vl_zs"
- aerialvg_bbox: 4,723
- screenspot_point_in_box: 1,272
- screenspotpro_point_in_box: 1,581
- ref_l4_bbox: 31,921

TASKS="countqa_qwen25vl_zs,countbenchqa_qwen25vl_zs,tallyqa_qwen25vl_zs,mme_realworld_lite_qwen25vl_zs,vstar_bench_qwen25vl_zs,visual_probe_easy_qwen25vl_zs,visual_probe_medium_qwen25vl_zs,visual_probe_hard_qwen25vl_zs"
- countqa: 1,528
- countbenchqa: 491
- tallyqa: 26,451
- mme_realworld_lite: 1,919
- vstar_bench: 191
- visual_probe_easy: 141
- visual_probe_medium: 268
- visual_probe_hard: 106
