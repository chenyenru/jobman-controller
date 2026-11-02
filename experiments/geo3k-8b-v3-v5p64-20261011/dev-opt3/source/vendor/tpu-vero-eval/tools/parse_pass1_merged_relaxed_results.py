#!/usr/bin/env python3
"""Parse pass@1 merged results into strict CSVs.

The output schema is intentionally narrow:

model,benchmark,run_dir,task_config,n_samples,n_hosts,accuracy,
relaxed_augmented,relaxed_human,relaxed_overall

Rows are emitted only when every column has a valid value from
merged_results.json. In relaxed-only mode, non-ChartQA rows are skipped because
they do not have relaxed_* metrics. In all-successful mode, non-ChartQA rows are
included when merged_results.json has a primary metric, with relaxed_* set to
NA because those metrics are not applicable.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


DEFAULT_LMMS_ROOT = Path("/home/rebecca/lmms_eval")
DEFAULT_QUEUE_LOG = DEFAULT_LMMS_ROOT / "pass1_20_queue_maxseqs2_20260610T205953Z.log"
DEFAULT_OUTPUT = DEFAULT_LMMS_ROOT / "chartqa_pass1_merged_relaxed_metrics.csv"

MODEL_LABELS = {
    "qwen3vl8b_instruct": "Qwen3-VL-Instruct",
    "qwen3vl8b_thinking": "Qwen3-VL-Thinking",
    "vero_8i": "Vero-8I",
    "vero_8t": "Vero-8T",
}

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

PRIMARY_METRICS = {
    "chartqa": "relaxed_overall",
    "mmmu_pro_vision": "individual_score",
    "realworldqa": "exact_match",
    "cv_bench": "cv_bench_acc",
    "vstar_bench": "vstar_overall_acc",
}

EXIT_RE = re.compile(
    r"^\[(?P<completed_at>[^\]]+)\] "
    r"(?P<model>\S+) (?P<benchmark>\S+) pass@1 exit=(?P<exit_code>\d+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a strict CSV of pass@1 relaxed metrics from merged_results.json."
    )
    parser.add_argument("--lmms-root", type=Path, default=DEFAULT_LMMS_ROOT)
    parser.add_argument("--queue-log", type=Path, default=DEFAULT_QUEUE_LOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--mode",
        choices=("relaxed", "all-successful"),
        default="relaxed",
        help=(
            "relaxed: require ChartQA relaxed metrics. "
            "all-successful: include any succeeded run with a primary metric in merged_results.json."
        ),
    )
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help="Consider failed queue entries too. Rows still require valid merged metrics.",
    )
    return parser.parse_args()


def discover_run_dir(lmms_root: Path, model_key: str, benchmark: str) -> Path | None:
    matches = sorted(lmms_root.glob(f"{model_key}_{benchmark}_pass1_*"))
    if not matches:
        return None
    return matches[-1]


def load_single_task_payload(merged_results_path: Path) -> tuple[str, dict] | None:
    if not merged_results_path.exists():
        return None
    data = json.loads(merged_results_path.read_text())
    if not data:
        return None
    if len(data) != 1:
        raise ValueError(f"Expected one task in {merged_results_path}, found {len(data)}")
    task_config, payload = next(iter(data.items()))
    return task_config, payload


def fmt_metric(value: object) -> str:
    if value is None:
        raise ValueError("missing metric")
    return f"{float(value):.3f}"


def row_from_merged(
    model_key: str, benchmark: str, run_dir: Path, mode: str
) -> dict[str, str] | None:
    loaded = load_single_task_payload(run_dir / "merged_results.json")
    if loaded is None:
        return None

    task_config, payload = loaded
    metrics = payload.get("metrics", {})
    primary_metric = PRIMARY_METRICS.get(benchmark)
    if primary_metric is None or primary_metric not in metrics:
        return None

    relaxed_metrics = {
        "relaxed_augmented": "relaxed_augmented_split",
        "relaxed_human": "relaxed_human_split",
        "relaxed_overall": "relaxed_overall",
    }
    has_relaxed_metrics = all(metric_name in metrics for metric_name in relaxed_metrics.values())
    if mode == "relaxed" and not has_relaxed_metrics:
        return None

    n_samples = payload.get("n_samples")
    n_hosts = payload.get("n_hosts")
    if n_samples is None or n_hosts is None:
        return None

    row = {
        "model": MODEL_LABELS.get(model_key, model_key),
        "benchmark": benchmark,
        "run_dir": run_dir.name,
        "task_config": task_config,
        "n_samples": str(n_samples),
        "n_hosts": str(n_hosts),
        "accuracy": fmt_metric(metrics[primary_metric]),
    }
    for output_name, metric_name in relaxed_metrics.items():
        if metric_name in metrics:
            row[output_name] = fmt_metric(metrics[metric_name])
        elif mode == "all-successful":
            row[output_name] = "NA"
        else:
            return None
    return row


def iter_queue_entries(queue_log: Path, include_failed: bool) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line in queue_log.read_text().splitlines():
        match = EXIT_RE.match(line)
        if not match:
            continue
        if match.group("exit_code") != "0" and not include_failed:
            continue
        entries.append((match.group("model"), match.group("benchmark")))
    return entries


def validate_rows(rows: list[dict[str, str]]) -> None:
    for index, row in enumerate(rows, start=1):
        missing = [field for field in FIELDS if row.get(field) in (None, "")]
        if missing:
            raise ValueError(f"row {index} has missing values for: {', '.join(missing)}")


def main() -> None:
    args = parse_args()
    rows: list[dict[str, str]] = []

    for model_key, benchmark in iter_queue_entries(args.queue_log, args.include_failed):
        run_dir = discover_run_dir(args.lmms_root, model_key, benchmark)
        if run_dir is None:
            continue
        row = row_from_merged(model_key, benchmark, run_dir, args.mode)
        if row is not None:
            rows.append(row)

    validate_rows(rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} row(s) to {args.output}")


if __name__ == "__main__":
    main()
