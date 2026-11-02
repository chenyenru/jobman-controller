#!/usr/bin/env python3
"""Rescore saved ChartQA pass@k sample files without rerunning generation."""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer
from lmms_eval.tasks._task_utils.passk_utils import calculate_passk
from lmms_eval.tasks.chartqa.utils import relaxed_correctness


PASSK_VALUES = (1, 3, 5, 10, 16, 32, 64, 128)
BOOKKEEPING_KEYS = {
    "doc_id",
    "idx",
    "doc_hash",
    "prompt_hash",
    "target_hash",
    "filtered_resps",
    "target",
    "input",
}


def _is_human(sample: dict) -> bool:
    if "relaxed_human_split" in sample:
        return True
    if "relaxed_augmented_split" in sample:
        return False
    return sample.get("type") == "human_test"


def _flatten_responses(sample: dict) -> list[str]:
    responses = sample.get("filtered_resps") or []
    if len(responses) == 1 and isinstance(responses[0], list):
        responses = responses[0]
    return [str(response) for response in responses]


def _rescore_sample(sample: dict) -> dict:
    target = sample["target"]
    responses = _flatten_responses(sample)
    human = _is_human(sample)
    scores = []
    for response in responses:
        pred = extract_final_answer(response)
        scores.append(1.0 if relaxed_correctness(pred, target) else 0.0)

    first_score = scores[0] if scores else 0.0
    num_correct = int(sum(scores))
    num_gen = len(scores)

    metrics = {"relaxed_overall": first_score}
    if human:
        metrics["relaxed_human_split"] = first_score
    else:
        metrics["relaxed_augmented_split"] = first_score

    for k in PASSK_VALUES:
        if k > num_gen:
            continue
        passk = calculate_passk(n=num_gen, c=num_correct, k=k)
        metrics[f"pass@{k}"] = passk
        if human:
            metrics[f"pass@{k}_human_split"] = passk
        else:
            metrics[f"pass@{k}_augmented_split"] = passk

    rescored = dict(sample)
    for key in list(rescored):
        if key not in BOOKKEEPING_KEYS and isinstance(rescored[key], (int, float, bool)):
            del rescored[key]
    rescored.update(metrics)
    return rescored


def _numeric_metric_keys(sample: dict) -> list[str]:
    return [
        key
        for key, value in sample.items()
        if key not in BOOKKEEPING_KEYS
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    ]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _stderr(values: list[float]) -> float | None:
    if len(values) <= 1:
        return 0.0 if values else None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))


def _task_name(path: Path) -> str:
    name = path.name
    prefix = "_samples_"
    return name.split(prefix, 1)[1].rsplit(".jsonl", 1)[0]


def _rescore_file(path: Path) -> tuple[str, Path, dict[str, list[float]], int]:
    task = _task_name(path)
    out_path = path.with_name(path.name.replace("_samples_", "_rescored_samples_"))
    metrics: dict[str, list[float]] = defaultdict(list)
    count = 0
    with path.open() as src, out_path.open("w") as dst:
        for line in src:
            if not line.strip():
                continue
            rescored = _rescore_sample(json.loads(line))
            dst.write(json.dumps(rescored, ensure_ascii=False) + "\n")
            count += 1
            for key in _numeric_metric_keys(rescored):
                metrics[key].append(float(rescored[key]))
    return task, out_path, metrics, count


def _write_shard_result(sample_path: Path, task: str, metrics: dict[str, list[float]], count: int) -> Path:
    result_path = sample_path.with_name(sample_path.name.split("_samples_", 1)[0] + "_rescored_results.json")
    result = {
        "results": {
            task: {
                "alias": task,
                **{
                    f"{metric},pass@k": _mean(values)
                    for metric, values in sorted(metrics.items())
                },
                **{
                    f"{metric}_stderr,pass@k": _stderr(values)
                    for metric, values in sorted(metrics.items())
                },
            }
        },
        "n-samples": {task: {"effective": count, "original": count}},
        "rescore": {
            "source_samples": str(sample_path),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scorer": "chartqa utils_passk.pass_at_k_final_answer",
        },
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return result_path


def rescore_run(run_dir: Path) -> None:
    sample_files = sorted(
        path
        for path in run_dir.glob("*/*_samples_chartqa_qwen3vl_thinking_zs_pass@128_2048.jsonl")
        if "_rescored_" not in path.name
    )
    if not sample_files:
        raise SystemExit(f"no ChartQA pass@128 sample files found under {run_dir}")

    merged: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    total_count: dict[str, int] = defaultdict(int)
    outputs = []
    for sample_path in sample_files:
        task, rescored_samples, metrics, count = _rescore_file(sample_path)
        result_path = _write_shard_result(sample_path, task, metrics, count)
        outputs.extend([rescored_samples, result_path])
        total_count[task] += count
        for metric, values in metrics.items():
            merged[task][metric].extend(values)

    merged_out = {
        task: {
            "n_samples": total_count[task],
            "metrics": {
                metric: _mean(values)
                for metric, values in sorted(metrics.items())
            },
            "stderrs": {
                metric: _stderr(values)
                for metric, values in sorted(metrics.items())
            },
        }
        for task, metrics in sorted(merged.items())
    }
    merged_path = run_dir / "merged_results_rescored.json"
    merged_path.write_text(json.dumps(merged_out, indent=2) + "\n")
    outputs.append(merged_path)

    print(f"[rescore] {run_dir}")
    for path in outputs:
        print(f"[rescore] wrote {path}")
    for task, data in merged_out.items():
        print(f"[rescore] {task}: n={data['n_samples']}")
        for metric, value in data["metrics"].items():
            print(f"  {metric}: {value:.6f}" if value is not None else f"  {metric}: null")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(f"usage: {argv[0]} RUN_DIR [RUN_DIR ...]", file=sys.stderr)
        return 2
    for run in argv[1:]:
        rescore_run(Path(run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
