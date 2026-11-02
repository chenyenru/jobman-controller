#!/usr/bin/env python3
"""Plot MMMU Pro Vision runtime and generation token-length comparisons."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


OUT_DIR = Path("/home/rebecca/lmms_eval")
LENGTHS_PATH = OUT_DIR / "mmmu_pro_vision_pass64_token_lengths.json"
STATS_PATH = OUT_DIR / "mmmu_pro_vision_pass64_token_stats.json"

RUNS = [
    {
        "label": "Qwen3-VL Instruct",
        "run_dir": Path("/home/rebecca/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass64_20260603T223058Z"),
        "task": "mmmu_pro_vision_qwen3_zs_pass@64",
        "tokenizer": Path("/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct"),
        "samples": [
            "gs://rebecca_central1/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass64_20260603T223058Z/t1v-n-7ba800a2-w-0/20260604_063127_samples_mmmu_pro_vision_qwen3_zs_pass@64.jsonl",
            "gs://rebecca_central1/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass64_20260603T223058Z/t1v-n-7ba800a2-w-1/20260604_063127_samples_mmmu_pro_vision_qwen3_zs_pass@64.jsonl",
            "gs://rebecca_central1/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass64_20260603T223058Z/t1v-n-7ba800a2-w-2/20260604_063127_samples_mmmu_pro_vision_qwen3_zs_pass@64.jsonl",
            "gs://rebecca_central1/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass64_20260603T223058Z/t1v-n-7ba800a2-w-3/20260604_063127_samples_mmmu_pro_vision_qwen3_zs_pass@64.jsonl",
        ],
        "generation_kwargs": {
            "max_new_tokens": 16384,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 40,
            "presence_penalty": 2.0,
            "do_sample": True,
        },
    },
    {
        "label": "Vero 8I",
        "run_dir": Path("/home/rebecca/lmms_eval/vero_8i_mmmu_pro_vision_pass64_20260604T194553Z"),
        "task": "mmmu_pro_vision_qwen3_zs_pass@64",
        "tokenizer": Path("/home/rebecca/bucket/models/Vero-Qwen3I-8B"),
        "samples": [
            "gs://rebecca_central1/lmms_eval/vero_8i_mmmu_pro_vision_pass64_20260604T194553Z/t1v-n-7ba800a2-w-0/20260605_034622_samples_mmmu_pro_vision_qwen3_zs_pass@64.jsonl",
            "gs://rebecca_central1/lmms_eval/vero_8i_mmmu_pro_vision_pass64_20260604T194553Z/t1v-n-7ba800a2-w-1/20260605_034622_samples_mmmu_pro_vision_qwen3_zs_pass@64.jsonl",
            "gs://rebecca_central1/lmms_eval/vero_8i_mmmu_pro_vision_pass64_20260604T194553Z/t1v-n-7ba800a2-w-2/20260605_034622_samples_mmmu_pro_vision_qwen3_zs_pass@64.jsonl",
            "gs://rebecca_central1/lmms_eval/vero_8i_mmmu_pro_vision_pass64_20260604T194553Z/t1v-n-7ba800a2-w-3/20260605_034622_samples_mmmu_pro_vision_qwen3_zs_pass@64.jsonl",
        ],
        "generation_kwargs": {
            "max_new_tokens": 16384,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 40,
            "presence_penalty": 2.0,
            "do_sample": True,
        },
    },
    {
        "label": "Qwen3-VL Thinking",
        "run_dir": Path("/home/rebecca/lmms_eval/qwen3vl8b_thinking_mmmu_pro_vision_pass64_20260605T231124Z"),
        "task": "mmmu_pro_vision_qwen3_thinking_zs_pass@64",
        "tokenizer": Path("/home/rebecca/bucket/models/Qwen3-VL-8B-Thinking"),
        "samples": [
            "gs://rebecca_central1/lmms_eval/qwen3vl8b_thinking_mmmu_pro_vision_pass64_20260605T231124Z/t1v-n-7ba800a2-w-0/20260606_071153_samples_mmmu_pro_vision_qwen3_thinking_zs_pass@64.jsonl",
            "gs://rebecca_central1/lmms_eval/qwen3vl8b_thinking_mmmu_pro_vision_pass64_20260605T231124Z/t1v-n-7ba800a2-w-1/20260606_071153_samples_mmmu_pro_vision_qwen3_thinking_zs_pass@64.jsonl",
            "gs://rebecca_central1/lmms_eval/qwen3vl8b_thinking_mmmu_pro_vision_pass64_20260605T231124Z/t1v-n-7ba800a2-w-2/20260606_071153_samples_mmmu_pro_vision_qwen3_thinking_zs_pass@64.jsonl",
            "gs://rebecca_central1/lmms_eval/qwen3vl8b_thinking_mmmu_pro_vision_pass64_20260605T231124Z/t1v-n-7ba800a2-w-3/20260606_071153_samples_mmmu_pro_vision_qwen3_thinking_zs_pass@64.jsonl",
        ],
        "generation_kwargs": {
            "max_new_tokens": 16384,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 1.5,
            "do_sample": True,
        },
    },
    {
        "label": "Vero 8T",
        "run_dir": Path("/home/rebecca/lmms_eval/vero_8t_mmmu_pro_vision_pass64_20260608T015312Z"),
        "task": "mmmu_pro_vision_qwen3_thinking_zs_pass@64",
        "tokenizer": Path("/home/rebecca/bucket/models/Qwen3-VL-8B-Thinking"),
        "tokenizer_note": "Vero 8T uses the Qwen3-VL-Thinking tokenizer locally.",
        "samples": [
            "/home/rebecca/lmms_eval/vero_8t_mmmu_pro_vision_pass64_20260608T015312Z/t1v-n-7ba800a2-w-0/20260608_123013_samples_mmmu_pro_vision_qwen3_thinking_zs_pass@64.jsonl",
            "/home/rebecca/lmms_eval/vero_8t_mmmu_pro_vision_pass64_20260608T015312Z/t1v-n-7ba800a2-w-1/20260608_095341_samples_mmmu_pro_vision_qwen3_thinking_zs_pass@64.jsonl",
            "/home/rebecca/lmms_eval/vero_8t_mmmu_pro_vision_pass64_20260608T015312Z/t1v-n-7ba800a2-w-2/20260608_095340_samples_mmmu_pro_vision_qwen3_thinking_zs_pass@64.jsonl",
            "/home/rebecca/lmms_eval/vero_8t_mmmu_pro_vision_pass64_20260608T015312Z/t1v-n-7ba800a2-w-3/20260608_095340_samples_mmmu_pro_vision_qwen3_thinking_zs_pass@64.jsonl",
        ],
        "generation_kwargs": {
            "max_new_tokens": 16384,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 1.5,
            "do_sample": True,
        },
    },
]

COLORS = {
    "Qwen3-VL Instruct": "#1b76d2",
    "Vero 8I": "#483e8c",
    "Qwen3-VL Thinking": "#dc8969",
    "Vero 8T": "#008a7a",
}
MARKERS = {
    "Qwen3-VL Instruct": "^",
    "Vero 8I": "o",
    "Qwen3-VL Thinking": "D",
    "Vero 8T": "s",
}
ESTIMATE_KS = [1, 2, 4, 8, 16, 32, 64]


def iter_lines(source: str) -> Iterable[str]:
    if source.startswith("gs://"):
        proc = subprocess.Popen(
            ["gcloud", "storage", "cat", source],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        yield from proc.stdout
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        ret = proc.wait()
        if ret:
            raise RuntimeError(f"gcloud storage cat failed for {source}: {stderr}")
    else:
        with Path(source).open() as f:
            yield from f


def flatten_responses(row: dict) -> list[str]:
    values = row.get("filtered_resps")
    if values is None:
        values = row.get("resps")
    if values is None:
        return []
    if len(values) == 1 and isinstance(values[0], list):
        values = values[0]
    return [str(value) for value in values]


def count_lengths_for_run(spec: dict) -> list[int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec["tokenizer"], trust_remote_code=True, local_files_only=True)
    lengths: list[int] = []
    for source in spec["samples"]:
        print(f"Reading {spec['label']}: {source}", flush=True)
        batch: list[str] = []
        for line in iter_lines(source):
            if not line.strip():
                continue
            batch.extend(flatten_responses(json.loads(line)))
            while len(batch) >= 256:
                chunk, batch = batch[:256], batch[256:]
                encoded = tokenizer(chunk, add_special_tokens=False, padding=False, truncation=False)
                lengths.extend(len(ids) for ids in encoded["input_ids"])
        if batch:
            encoded = tokenizer(batch, add_special_tokens=False, padding=False, truncation=False)
            lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def load_or_build_lengths(rebuild: bool) -> dict[str, list[int]]:
    if LENGTHS_PATH.exists() and not rebuild:
        return json.loads(LENGTHS_PATH.read_text())

    lengths = {}
    for spec in RUNS:
        lengths[spec["label"]] = count_lengths_for_run(spec)
        print(f"{spec['label']}: {len(lengths[spec['label']])} completions", flush=True)
    LENGTHS_PATH.write_text(json.dumps(lengths) + "\n")
    print(f"Wrote {LENGTHS_PATH}")
    return lengths


def percentile(sorted_values: list[int], q: float) -> float:
    if not sorted_values:
        return float("nan")
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def load_result(run_dir: Path) -> dict:
    data = json.loads((run_dir / "merged_results.json").read_text())
    return next(iter(data.values()))


def format_hours(seconds: float | int | None) -> float:
    return (seconds or 0) / 3600


def compact(value: float, _pos=None) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.0f}M"
    if value >= 1_000:
        return f"{value / 1_000:.0f}K"
    return f"{value:g}"


def save_all(fig, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    print(f"Wrote {output}")
    print(f"Wrote {output.with_suffix('.png')}")
    print(f"Wrote {output.with_suffix('.svg')}")


def build_stats(lengths_by_label: dict[str, list[int]]) -> list[dict]:
    rows = []
    for spec in RUNS:
        result = load_result(spec["run_dir"])
        lengths = sorted(lengths_by_label[spec["label"]])
        kwargs = spec["generation_kwargs"]
        rows.append(
            {
                "label": spec["label"],
                "task": spec["task"],
                "n_samples": result["n_samples"],
                "n_hosts": result["n_hosts"],
                "completion_count": len(lengths),
                "tokenizer": str(spec["tokenizer"]),
                "tokenizer_note": spec.get("tokenizer_note", ""),
                "generation_kwargs": kwargs,
                "max_new_tokens": kwargs["max_new_tokens"],
                "temperature": kwargs["temperature"],
                "top_p": kwargs["top_p"],
                "top_k": kwargs["top_k"],
                "presence_penalty": kwargs["presence_penalty"],
                "do_sample": kwargs["do_sample"],
                "total_walltime_hours": format_hours(result["timing"].get("total_walltime_seconds")),
                "preparation_hours": format_hours(result["timing"].get("preparation_time_seconds")),
                "inference_hours": format_hours(result["timing"].get("inference_time_seconds")),
                "other_hours": max(
                    0.0,
                    format_hours(result["timing"].get("total_walltime_seconds"))
                    - format_hours(result["timing"].get("preparation_time_seconds"))
                    - format_hours(result["timing"].get("inference_time_seconds")),
                ),
                "mean_completion_tokens": statistics.fmean(lengths),
                "median_completion_tokens": percentile(lengths, 0.5),
                "p90_completion_tokens": percentile(lengths, 0.9),
                "p95_completion_tokens": percentile(lengths, 0.95),
                "p99_completion_tokens": percentile(lengths, 0.99),
                "max_completion_tokens": max(lengths),
                "total_completion_tokens": sum(lengths),
                "hit_max_new_tokens_count": sum(v >= kwargs["max_new_tokens"] for v in lengths),
                "hit_max_new_tokens_rate": sum(v >= kwargs["max_new_tokens"] for v in lengths) / len(lengths),
            }
        )
    STATS_PATH.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Wrote {STATS_PATH}")

    csv_path = OUT_DIR / "mmmu_pro_vision_pass64_token_runtime_stats.csv"
    cols = [
        "label",
        "n_samples",
        "n_hosts",
        "completion_count",
        "total_walltime_hours",
        "preparation_hours",
        "inference_hours",
        "mean_completion_tokens",
        "median_completion_tokens",
        "p90_completion_tokens",
        "p95_completion_tokens",
        "p99_completion_tokens",
        "max_completion_tokens",
        "total_completion_tokens",
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "presence_penalty",
        "do_sample",
    ]
    csv_path.write_text(
        ",".join(cols)
        + "\n"
        + "\n".join(",".join(str(row[c]) for c in cols) for row in rows)
        + "\n"
    )
    print(f"Wrote {csv_path}")
    return rows


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_runtime(rows: list[dict]) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
    labels = [r["label"].replace("Qwen3-VL ", "Qwen3\n").replace("Vero ", "Vero\n") for r in rows]
    xs = np.arange(len(rows))
    prep = np.array([r["preparation_hours"] for r in rows])
    infer = np.array([r["inference_hours"] for r in rows])
    other = np.array([r["other_hours"] for r in rows])

    ax.bar(xs, prep, color="#483e8c", edgecolor="black", linewidth=0.5, label="preparation")
    ax.bar(xs, infer, bottom=prep, color="#1b76d2", edgecolor="black", linewidth=0.5, label="inference")
    ax.bar(xs, other, bottom=prep + infer, color="#dc8969", edgecolor="black", linewidth=0.5, label="other")
    for x, row in zip(xs, rows):
        ax.text(
            x,
            row["total_walltime_hours"] + 1.0,
            f"{row['total_walltime_hours']:.1f}h",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title("MMMU Pro Vision pass@64 runtime", loc="left", fontsize=13, fontweight="normal")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("wall time (hours)")
    ax.grid(True, axis="y", color="#999999", alpha=0.22, linestyle="--", linewidth=0.7)
    ax.legend(loc="upper left", frameon=False)
    save_all(fig, OUT_DIR / "mmmu_pro_vision_pass64_runtime_comparison.pdf")


def plot_tokens(rows: list[dict], lengths_by_label: dict[str, list[int]]) -> None:
    apply_style()
    fig, (ax_dist, ax_summary) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.5),
        gridspec_kw={"width_ratios": [1.65, 1.0]},
        constrained_layout=True,
    )
    fig.suptitle("MMMU Pro Vision pass@64 completion token lengths", fontsize=14, fontweight="normal")

    max_len = max(max(v) for v in lengths_by_label.values())
    bins = np.linspace(0, np.log10(max_len), 120)
    for row in rows:
        label = row["label"]
        lengths = np.array(lengths_by_label[label], dtype=float)
        log_lengths = np.log10(np.maximum(lengths, 1.0))
        density, edges = np.histogram(log_lengths, bins=bins, density=True)
        centers = 10 ** ((edges[:-1] + edges[1:]) / 2)
        ax_dist.plot(
            centers,
            density,
            color=COLORS[label],
            marker=MARKERS[label],
            markevery=12,
            markersize=3.8,
            linewidth=1.9,
            label=label,
        )
        ax_dist.fill_between(centers, density, color=COLORS[label], alpha=0.04)

    ax_dist.set_xscale("log")
    ax_dist.set_xlabel("completion tokens, log scale")
    ax_dist.set_ylabel("density")
    ax_dist.xaxis.set_major_formatter(FuncFormatter(compact))
    ax_dist.grid(True, axis="y", color="#999999", alpha=0.24, linestyle="--", linewidth=0.7)
    ax_dist.grid(True, axis="x", color="#999999", alpha=0.10, linestyle="--", linewidth=0.6)
    ax_dist.legend(loc="upper right", frameon=False, fontsize=8.5)

    xs = np.arange(len(rows))
    mean_values = [r["mean_completion_tokens"] for r in rows]
    max_values = [r["max_completion_tokens"] for r in rows]
    width = 0.34
    ax_summary.bar(xs - width / 2, mean_values, width=width, color=[COLORS[r["label"]] for r in rows], alpha=0.75, label="mean")
    ax_summary.bar(xs + width / 2, max_values, width=width, color=[COLORS[r["label"]] for r in rows], alpha=0.35, label="max")
    for x, row in zip(xs, rows):
        ax_summary.text(x + width / 2, row["max_completion_tokens"] + max_len * 0.015, f"{row['max_completion_tokens']}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax_summary.set_xticks(xs)
    ax_summary.set_xticklabels([r["label"].replace("Qwen3-VL ", "Qwen3\n").replace("Vero ", "Vero\n") for r in rows])
    ax_summary.set_ylabel("completion tokens")
    ax_summary.yaxis.set_major_formatter(FuncFormatter(compact))
    ax_summary.grid(True, axis="y", color="#999999", alpha=0.22, linestyle="--", linewidth=0.7)
    ax_summary.legend(loc="upper left", frameon=False)
    save_all(fig, OUT_DIR / "mmmu_pro_vision_pass64_token_length_comparison.pdf")


def estimate_runtime_by_k(rows: list[dict], lengths_by_label: dict[str, list[int]]) -> list[dict]:
    estimates = []
    for row in rows:
        label = row["label"]
        lengths = lengths_by_label[label]
        completions_per_doc = row["completion_count"] // row["n_samples"]
        if completions_per_doc <= 0 or row["completion_count"] % row["n_samples"]:
            raise ValueError(f"Cannot infer completions per document for {label}")
        if max(ESTIMATE_KS) > completions_per_doc:
            raise ValueError(f"Requested k>{completions_per_doc} for {label}")

        total_tokens_k64 = sum(lengths)
        for k in ESTIMATE_KS:
            total_tokens_k = 0
            for start in range(0, len(lengths), completions_per_doc):
                total_tokens_k += sum(lengths[start : start + k])

            estimate_scale = total_tokens_k / total_tokens_k64 if total_tokens_k64 else 0.0
            inference_hours = row["inference_hours"] * estimate_scale
            estimates.append(
                {
                    "label": label,
                    "k": k,
                    "completion_tokens": total_tokens_k,
                    "completion_tokens_millions": total_tokens_k / 1_000_000,
                    "estimate_scale_vs_k64": estimate_scale,
                    "estimated_inference_hours": inference_hours,
                    "estimated_walltime_hours": row["preparation_hours"] + inference_hours,
                    "measured_k64_inference_hours": row["inference_hours"],
                    "measured_k64_walltime_hours": row["total_walltime_hours"],
                }
            )

    csv_path = OUT_DIR / "mmmu_pro_vision_pass64_estimated_runtime_by_k.csv"
    cols = [
        "label",
        "k",
        "completion_tokens",
        "completion_tokens_millions",
        "estimate_scale_vs_k64",
        "estimated_inference_hours",
        "estimated_walltime_hours",
        "measured_k64_inference_hours",
        "measured_k64_walltime_hours",
    ]
    csv_path.write_text(
        ",".join(cols)
        + "\n"
        + "\n".join(",".join(str(row[c]) for c in cols) for row in estimates)
        + "\n"
    )
    print(f"Wrote {csv_path}")
    return estimates


def plot_estimated_runtime_by_k(rows: list[dict], lengths_by_label: dict[str, list[int]]) -> None:
    estimates = estimate_runtime_by_k(rows, lengths_by_label)
    by_label = {row["label"]: [] for row in rows}
    for estimate in estimates:
        by_label[estimate["label"]].append(estimate)

    apply_style()
    fig, ax = plt.subplots(figsize=(7.8, 4.8), constrained_layout=True)
    for row in rows:
        label = row["label"]
        values = sorted(by_label[label], key=lambda item: item["k"])
        xs = [item["k"] for item in values]
        ys = [item["estimated_inference_hours"] for item in values]
        ax.plot(
            xs,
            ys,
            color=COLORS[label],
            marker=MARKERS[label],
            markersize=5.0,
            linewidth=2.0,
            label=label,
        )

    ax.set_title("Estimated MMMU Pro Vision runtime by k", loc="left", fontsize=13, fontweight="normal")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ESTIMATE_KS)
    ax.set_xticklabels([str(k) for k in ESTIMATE_KS])
    ax.set_xlabel("k completions per document")
    ax.set_ylabel("estimated inference time (hours)")
    ax.grid(True, axis="y", color="#999999", alpha=0.24, linestyle="--", linewidth=0.7)
    ax.grid(True, axis="x", color="#999999", alpha=0.12, linestyle="--", linewidth=0.6)
    ax.legend(loc="upper left", frameon=False)
    ax.text(
        0.0,
        -0.18,
        "Estimate scales measured pass@64 inference time by observed first-k completion-token volume.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="#555555",
    )
    save_all(fig, OUT_DIR / "mmmu_pro_vision_pass64_estimated_runtime_by_k.pdf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-lengths", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lengths_by_label = load_or_build_lengths(rebuild=args.rebuild_lengths)
    rows = build_stats(lengths_by_label)
    plot_runtime(rows)
    plot_tokens(rows, lengths_by_label)
    plot_estimated_runtime_by_k(rows, lengths_by_label)


if __name__ == "__main__":
    main()
