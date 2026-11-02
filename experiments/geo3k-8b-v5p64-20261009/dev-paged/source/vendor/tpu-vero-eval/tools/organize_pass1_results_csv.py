#!/usr/bin/env python3
"""Organize current pass@1 merged results into a comparison CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_LMMS_ROOT = Path("/home/rebecca/lmms_eval")
DEFAULT_OUTPUT = DEFAULT_LMMS_ROOT / "pass1_succeeded_merged_results.csv"

FIELDS = [
    "model",
    "benchmark",
    "run_dir",
    "task_config",
    "n_samples",
    "n_hosts",
    "accuracy",
    "relaxed_augmented",
    "relaxed_human",
    "relaxed_overall",
]

MODELS = [
    ("qwen3vl8b_instruct", "Qwen3-VL-Instruct"),
    ("qwen3vl8b_thinking", "Qwen3-VL-Thinking"),
    ("vero_8i", "Vero-8I"),
    ("vero_8t", "Vero-8T"),
]

BENCHMARKS = [
    "cv_bench",
    "chartqa",
    "mmmu_pro_vision",
    "vstar_bench",
    "realworldqa",
]

PRIMARY_METRICS = {
    "chartqa": "relaxed_overall",
    "mmmu_pro_vision": "individual_score",
    "realworldqa": "exact_match",
    "cv_bench": "cv_bench_acc",
    "vstar_bench": "vstar_overall_acc",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmms-root", type=Path, default=DEFAULT_LMMS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_merged(run_dir: Path) -> tuple[str, dict] | None:
    merged_path = run_dir / "merged_results.json"
    if not merged_path.exists():
        return None
    data = json.loads(merged_path.read_text())
    if not data or len(data) != 1:
        return None
    return next(iter(data.items()))


def is_valid_run(run_dir: Path, benchmark: str) -> bool:
    loaded = load_merged(run_dir)
    if loaded is None:
        return False
    _, payload = loaded
    metrics = payload.get("metrics", {})
    primary = PRIMARY_METRICS[benchmark]
    return (
        primary in metrics
        and payload.get("n_samples") is not None
        and payload.get("n_hosts") is not None
    )


def run_sort_key(run_dir: Path) -> tuple[int, str]:
    # Prefer completed patched MMMU reruns when present; otherwise latest run.
    patched_rank = 1 if "_patched_" in run_dir.name else 0
    return patched_rank, run_dir.name


def discover_run(lmms_root: Path, model_key: str, benchmark: str) -> Path | None:
    matches = [
        path
        for path in lmms_root.glob(f"{model_key}_{benchmark}*_pass1_*")
        if path.is_dir() and is_valid_run(path, benchmark)
    ]
    if not matches:
        return None
    return sorted(matches, key=run_sort_key)[-1]


def fmt(value: object) -> str:
    return f"{float(value):.3f}"


def row_from_run(model_label: str, benchmark: str, run_dir: Path) -> dict[str, str]:
    task_config, payload = load_merged(run_dir) or ("", {})
    metrics = payload.get("metrics", {})
    primary = PRIMARY_METRICS[benchmark]
    row = {
        "model": model_label,
        "benchmark": benchmark,
        "run_dir": run_dir.name,
        "task_config": task_config,
        "n_samples": str(payload["n_samples"]),
        "n_hosts": str(payload["n_hosts"]),
        "accuracy": fmt(metrics[primary]),
        "relaxed_augmented": "NA",
        "relaxed_human": "NA",
        "relaxed_overall": "NA",
    }
    if benchmark == "chartqa":
        row["relaxed_augmented"] = fmt(metrics["relaxed_augmented_split"])
        row["relaxed_human"] = fmt(metrics["relaxed_human_split"])
        row["relaxed_overall"] = fmt(metrics["relaxed_overall"])
    return row


def main() -> None:
    args = parse_args()
    rows: list[dict[str, str]] = []
    missing: list[str] = []

    for model_key, model_label in MODELS:
        for benchmark in BENCHMARKS:
            run_dir = discover_run(args.lmms_root, model_key, benchmark)
            if run_dir is None:
                missing.append(f"{model_label}/{benchmark}")
                continue
            rows.append(row_from_run(model_label, benchmark, run_dir))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} row(s) to {args.output}")
    if missing:
        print("missing valid merged results:")
        for item in missing:
            print(f"  {item}")


if __name__ == "__main__":
    main()
