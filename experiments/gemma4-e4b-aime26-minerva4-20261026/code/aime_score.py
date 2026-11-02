#!/usr/bin/env python3
"""Strict AIME 2026 scorer shared by MaxText and AfterPretraining runs."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


BOX_START = re.compile(r"\\boxed\s*\{")
FONT_WRAPPERS = (r"\text", r"\mathrm", r"\mathbf", r"\mathsf", r"\mathtt")
INTEGER = re.compile(r"^[+-]?\d{1,3}$")


def _balanced_box_contents(text: str) -> list[str]:
    """Return contents of every syntactically balanced ``\\boxed{...}``."""
    boxes: list[str] = []
    for match in BOX_START.finditer(text):
        start = match.end()
        depth = 1
        pos = start
        while pos < len(text) and depth:
            if text[pos] == "{" and (pos == 0 or text[pos - 1] != "\\"):
                depth += 1
            elif text[pos] == "}" and (pos == 0 or text[pos - 1] != "\\"):
                depth -= 1
            pos += 1
        if depth == 0:
            boxes.append(text[start : pos - 1])
    return boxes


def _unwrap_entire_command(value: str, command: str) -> str | None:
    prefix = command + "{"
    if not value.startswith(prefix) or not value.endswith("}"):
        return None
    depth = 0
    for index in range(len(command), len(value)):
        char = value[index]
        if char == "{" and (index == 0 or value[index - 1] != "\\"):
            depth += 1
        elif char == "}" and (index == 0 or value[index - 1] != "\\"):
            depth -= 1
            if depth == 0 and index != len(value) - 1:
                return None
    return value[len(prefix) : -1] if depth == 0 else None


def normalize_boxed_integer(boxed: str) -> int | None:
    value = boxed.strip()
    if value.startswith("$") and value.endswith("$") and len(value) >= 2:
        value = value[1:-1].strip()
    changed = True
    while changed:
        changed = False
        for command in FONT_WRAPPERS:
            unwrapped = _unwrap_entire_command(value, command)
            if unwrapped is not None:
                value = unwrapped.strip()
                changed = True
                break
    value = re.sub(r"\s+", "", value)
    if not INTEGER.fullmatch(value):
        return None
    parsed = int(value, 10)
    return parsed if 0 <= parsed <= 999 else None


def extract_last_boxed_integer(response: str) -> int | None:
    boxes = _balanced_box_contents(response)
    return normalize_boxed_integer(boxes[-1]) if boxes else None


def _majority(values: list[int | None]) -> int | None:
    parsed = [value for value in values if value is not None]
    if not parsed:
        return None
    counts = Counter(parsed)
    best_count = max(counts.values())
    # Deterministic tie-break: earliest sample among equally frequent answers.
    return next(value for value in parsed if counts[value] == best_count)


def score(records: list[dict], gold: dict[int, int], samples_per_problem: int) -> dict:
    expected_indices = set(gold)
    observed: dict[int, dict[int, dict]] = defaultdict(dict)
    for record in records:
        problem_idx = int(record["problem_idx"])
        sample_idx = int(record["sample_idx"])
        if problem_idx not in expected_indices:
            raise ValueError(f"unknown problem_idx={problem_idx}")
        if sample_idx in observed[problem_idx]:
            raise ValueError(f"duplicate key ({problem_idx}, {sample_idx})")
        observed[problem_idx][sample_idx] = record

    expected_samples = set(range(samples_per_problem))
    for problem_idx in sorted(expected_indices):
        actual = set(observed[problem_idx])
        if actual != expected_samples:
            raise ValueError(
                f"problem {problem_idx}: sample_idx must be 0..{samples_per_problem - 1}; "
                f"missing={sorted(expected_samples - actual)}, extra={sorted(actual - expected_samples)}"
            )

    per_problem = []
    sample_correct = 0
    parse_failures = 0
    majority_correct = 0
    for problem_idx in sorted(expected_indices):
        predictions: list[int | None] = []
        for sample_idx in range(samples_per_problem):
            record = observed[problem_idx][sample_idx]
            prediction = extract_last_boxed_integer(str(record["response"]))
            predictions.append(prediction)
            parse_failures += prediction is None
            sample_correct += prediction == gold[problem_idx]
        majority = _majority(predictions)
        majority_correct += majority == gold[problem_idx]
        per_problem.append(
            {
                "problem_idx": problem_idx,
                "gold": gold[problem_idx],
                "predictions": predictions,
                "correct_samples": sum(value == gold[problem_idx] for value in predictions),
                "majority_prediction": majority,
                "majority_correct": majority == gold[problem_idx],
            }
        )

    total = len(expected_indices) * samples_per_problem
    return {
        "problem_count": len(expected_indices),
        "samples_per_problem": samples_per_problem,
        "total_samples": total,
        "sample_correct": sample_correct,
        "sample_accuracy": sample_correct / total,
        "parse_failures": parse_failures,
        "parse_failure_rate": parse_failures / total,
        "majority_correct": majority_correct,
        "majority_accuracy": majority_correct / len(expected_indices),
        "per_problem": per_problem,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True, help="JSONL with problem_idx, sample_idx, response")
    parser.add_argument("--dataset", type=Path, required=True, help="JSONL with problem_idx and answer")
    parser.add_argument("--samples-per-problem", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    dataset = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    if len(dataset) != 30:
        raise ValueError(f"expected 30 dataset rows, got {len(dataset)}")
    gold = {int(row["problem_idx"]): int(row["answer"]) for row in dataset}
    if set(gold) != set(range(1, 31)):
        raise ValueError("dataset problem_idx must be exactly 1..30")
    records = [json.loads(line) for line in args.responses.read_text().splitlines() if line.strip()]
    result = score(records, gold, args.samples_per_problem)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
