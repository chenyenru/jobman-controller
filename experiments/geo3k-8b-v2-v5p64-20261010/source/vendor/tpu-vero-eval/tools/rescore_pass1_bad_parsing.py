#!/usr/bin/env python3
"""Rescore pass@1 runs affected by answer parsing bugs.

This intentionally avoids rerunning generation. It reads the existing
`*_samples_*.jsonl` files, recomputes only the affected per-sample metrics, and
writes a corrected `merged_results.json` for each run.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer
from lmms_eval.tasks.mmmu_pro.utils import parse_mcq
from lmms_eval.tasks.realworldqa.utils import (
    _extract_answer_letter,
    _extract_mcq_from_question,
)


DEFAULT_RUNS = {
    "mmmu_instruct": Path(
        "/home/rebecca/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass1_20260610T223920Z"
    ),
    "mmmu_thinking": Path(
        "/home/rebecca/lmms_eval/qwen3vl8b_thinking_mmmu_pro_vision_pass1_20260611T062037Z"
    ),
    "realworldqa_instruct": Path(
        "/home/rebecca/lmms_eval/qwen3vl8b_instruct_realworldqa_pass1_20260611T033457Z"
    ),
    "realworldqa_thinking": Path(
        "/home/rebecca/lmms_eval/qwen3vl8b_thinking_realworldqa_pass1_20260611T122705Z"
    ),
}

TASK_CONFIGS = {
    "mmmu_instruct": "mmmu_pro_vision_qwen3_zs",
    "mmmu_thinking": "mmmu_pro_vision_qwen3_thinking_zs",
    "realworldqa_instruct": "realworldqa_qwen3_zs",
    "realworldqa_thinking": "realworldqa_qwen3_thinking_zs",
}


def sample_files(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("*/*_samples_*.jsonl"))


def raw_response(row: dict) -> str:
    resps = row.get("resps")
    if isinstance(resps, list) and resps:
        first = resps[0]
        if isinstance(first, list) and first:
            return str(first[0])
        return str(first)

    filtered = row.get("filtered_resps")
    if isinstance(filtered, list) and filtered:
        return str(filtered[0])
    return ""


def normalize_open_answer(value: object) -> str:
    text = "" if value is None else str(value)
    return text.lower().strip().rstrip(".")


def rescore_realworldqa(row: dict) -> tuple[float, str]:
    final = extract_final_answer(raw_response(row))
    target = normalize_open_answer(row.get("target"))

    question = row.get("input", "")
    _question_text, options = _extract_mcq_from_question(question)
    if options:
        option_labels = ["A", "B", "C", "D"]
        index2ans = {letter: text for letter, text in options}
        pred_letter = _extract_answer_letter(
            final,
            option_labels=option_labels,
            index2ans=index2ans,
        )
        pred = pred_letter.lower().strip() if pred_letter else normalize_open_answer(final)
    else:
        pred = normalize_open_answer(final)

    return (1.0 if pred == target else 0.0), pred


def rescore_mmmu(row: dict) -> tuple[float, str]:
    # MMMU-Pro Vision standard tasks use ten options, A-J.
    all_choices = list("ABCDEFGHIJ")
    final = extract_final_answer(raw_response(row))
    pred = parse_mcq(final, all_choices)
    target = str(row.get("target", "")).strip().upper()
    return (1.0 if pred == target else 0.0), pred


def write_merged(run_dir: Path, task_config: str, metric_name: str, scores: list[float], n_hosts: int) -> None:
    path = run_dir / "merged_results.json"
    if path.exists():
        backup = run_dir / f"merged_results.before_bad_parsing_rescore_{int(time.time())}.json"
        shutil.copy2(path, backup)

    payload = {
        task_config: {
            "n_samples": len(scores),
            "n_hosts": n_hosts,
            "metrics": {
                metric_name: sum(scores) / len(scores) if scores else None,
            },
            "rescored": {
                "reason": "Recomputed from saved sample JSONL after parser/prompt audit.",
                "metric": metric_name,
            },
        }
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def rescore_run(name: str, run_dir: Path, dry_run: bool) -> dict:
    files = sample_files(run_dir)
    if not files:
        raise FileNotFoundError(f"no sample JSONLs under {run_dir}")

    scores: list[float] = []
    changed_scores = 0
    changed_preds = 0
    hosts = {path.parent.name for path in files}
    examples = []

    for path in files:
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if name in ("mmmu_instruct", "mmmu_thinking"):
                    new_score, pred = rescore_mmmu(row)
                    old_score = float(row.get("individual_score", 0.0))
                    old_pred = row.get("mmmu_acc", {}).get("parsed_pred")
                    metric_name = "individual_score"
                else:
                    new_score, pred = rescore_realworldqa(row)
                    old_score = float(row.get("exact_match", 0.0))
                    old_pred = None
                    metric_name = "exact_match"

                scores.append(new_score)
                if new_score != old_score:
                    changed_scores += 1
                    if len(examples) < 8:
                        examples.append(
                            {
                                "doc_id": row.get("doc_id"),
                                "target": row.get("target"),
                                "old_score": old_score,
                                "new_score": new_score,
                                "new_pred": pred,
                            }
                        )
                if old_pred is not None and old_pred != pred:
                    changed_preds += 1

    if not dry_run:
        write_merged(run_dir, TASK_CONFIGS[name], metric_name, scores, len(hosts))

    return {
        "name": name,
        "run_dir": str(run_dir),
        "n_samples": len(scores),
        "n_hosts": len(hosts),
        "metric": metric_name,
        "accuracy": sum(scores) / len(scores),
        "changed_scores": changed_scores,
        "changed_preds": changed_preds,
        "examples": examples,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        choices=sorted(DEFAULT_RUNS),
        help="Run key to rescore. Defaults to all known affected runs.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keys = args.run or list(DEFAULT_RUNS)
    reports = [rescore_run(key, DEFAULT_RUNS[key], args.dry_run) for key in keys]
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
