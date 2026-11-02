#!/usr/bin/env python3
"""Build the CountQA and ScreenSpot-Pro pass@1 comparison sheet."""

import argparse
import csv
import json
from pathlib import Path


DEFAULT_OUTPUT = Path("/home/rebecca/lmms_eval/countqa_screenspotpro_pass1_comparison.csv")
RUNS = (
    ("CountQA", "Qwen3-VL 8B Instruct", "countqa_qwen3vl_zs", "qwen3vl8b_instruct_countqa_pass1_native", "exact_match"),
    ("CountQA", "Qwen3-VL 8B Thinking", "countqa_qwen3vl_thinking_zs", "qwen3vl8b_thinking_countqa_pass1_native", "exact_match"),
    ("CountQA", "Vero 8I", "countqa_reasoning", "vero_8i_countqa_pass1_native", "exact_match"),
    ("CountQA", "Vero 8T", "countqa_reasoning_samplingq3", "vero_8t_countqa_pass1_native", "exact_match"),
    (
        "ScreenSpot-Pro",
        "Qwen3-VL 8B Instruct",
        "screenspotpro_point_in_box_qwen3vl_zs",
        "qwen3vl8b_instruct_screenspotpro_pass1_native",
        "screenspot_PointInBox_ACC",
    ),
    (
        "ScreenSpot-Pro",
        "Qwen3-VL 8B Thinking",
        "screenspotpro_point_in_box_qwen3vl_thinking_zs",
        "qwen3vl8b_thinking_screenspotpro_pass1_native",
        "screenspot_PointInBox_ACC",
    ),
    (
        "ScreenSpot-Pro",
        "Vero 8I",
        "screenspotpro_point_in_box_reasoning",
        "vero_8i_screenspotpro_pass1_native",
        "screenspot_PointInBox_ACC",
    ),
    (
        "ScreenSpot-Pro",
        "Vero 8T",
        "screenspotpro_point_in_box_reasoning_samplingq3",
        "vero_8t_screenspotpro_pass1_native",
        "screenspot_PointInBox_ACC",
    ),
)

OFFICIAL_BASELINES = (
    (
        "CountQA",
        "Gemini 2.5 Pro",
        "exact_match",
        42.93,
        "Direct integer answer; exact-match percentage on 1,528 questions.",
        "https://arxiv.org/abs/2508.06585",
        "CountQA paper Table 2; top reported baseline.",
    ),
    (
        "CountQA",
        "QwenVLMax",
        "exact_match",
        30.45,
        "Direct integer answer; exact-match percentage on 1,528 questions.",
        "https://arxiv.org/abs/2508.06585",
        "CountQA paper Table 2; closest reported Qwen-family baseline.",
    ),
    (
        "ScreenSpot-Pro",
        "OS-Atlas-7B",
        "screenspot_PointInBox_ACC",
        18.9,
        "Single predicted point, or center of a predicted box; point-in-box accuracy on 1,581 tasks.",
        "https://likaixin2000.github.io/papers/ScreenSpot_Pro.pdf",
        "ScreenSpot-Pro paper Table 2; top end-to-end baseline.",
    ),
    (
        "ScreenSpot-Pro",
        "Qwen2-VL-7B",
        "screenspot_PointInBox_ACC",
        1.6,
        "Single predicted point, or center of a predicted box; point-in-box accuracy on 1,581 tasks.",
        "https://likaixin2000.github.io/papers/ScreenSpot_Pro.pdf",
        "ScreenSpot-Pro paper Table 2; closest reported Qwen-family baseline.",
    ),
)

FIELDS = (
    "source_type",
    "status",
    "benchmark",
    "model",
    "task",
    "run_name",
    "metric",
    "score_percent",
    "n_samples",
    "protocol",
    "delta_pp",
    "source",
    "notes",
)


def measured_row(root: Path, benchmark: str, model: str, task: str, run_name: str, metric: str) -> dict:
    result_path = root / run_name / "merged_results.json"
    row = {
        "source_type": "measured",
        "status": "pending",
        "benchmark": benchmark,
        "model": model,
        "task": task,
        "run_name": run_name,
        "metric": metric,
        "score_percent": "",
        "n_samples": "",
        "protocol": "Single deterministic generation; this is not expected c/64 pass@1 from a pass@64 run.",
        "delta_pp": "",
        "source": str(result_path),
        "notes": "",
    }
    if not result_path.is_file():
        return row

    payload = json.loads(result_path.read_text())
    task_result = payload.get(task)
    if task_result is None and len(payload) == 1:
        task_result = next(iter(payload.values()))
    if task_result is None or metric not in task_result.get("metrics", {}):
        row["status"] = "result_missing_metric"
        return row

    row["status"] = "complete"
    row["score_percent"] = f"{100 * float(task_result['metrics'][metric]):.4f}"
    row["n_samples"] = task_result.get("n_samples", "")
    return row


def official_rows() -> list[dict]:
    rows = []
    for benchmark, model, metric, score, protocol, source, notes in OFFICIAL_BASELINES:
        rows.append(
            {
                "source_type": "official_paper",
                "status": "verified",
                "benchmark": benchmark,
                "model": model,
                "task": "",
                "run_name": "",
                "metric": metric,
                "score_percent": f"{score:.4f}",
                "n_samples": 1528 if benchmark == "CountQA" else 1581,
                "protocol": protocol,
                "delta_pp": "",
                "source": source,
                "notes": notes + " Delta omitted because no evaluated model is an exact model/protocol match.",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=Path("/home/rebecca/lmms_eval"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = [measured_row(args.run_root, *run) for run in RUNS]
    rows.extend(official_rows())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
