#!/usr/bin/env python3
"""Plot ChartQA pass@128 generation token-use statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


DEFAULT_STATS = Path("/home/rebecca/lmms_eval/chartqa_pass128_token_stats.json")
DEFAULT_LENGTHS = Path("/home/rebecca/lmms_eval/chartqa_pass128_token_lengths.json")
DEFAULT_OUTPUT = Path("/home/rebecca/lmms_eval/chartqa_pass128_token_stats.pdf")

MODEL_COLORS = {
    "Vero Instruct": "#483e8c",
    "Vero Thinking": "#008a7a",
    "Qwen3-VL Instruct": "#1b76d2",
    "Qwen3-VL Thinking": "#dc8969",
}
MODEL_MARKERS = {
    "Vero Instruct": "o",
    "Vero Thinking": "s",
    "Qwen3-VL Instruct": "^",
    "Qwen3-VL Thinking": "D",
}
MODEL_LINESTYLES = {
    "Vero Instruct": "--",
    "Vero Thinking": "-",
    "Qwen3-VL Instruct": "-",
    "Qwen3-VL Thinking": "-",
}
MODEL_ALPHA = {
    "Vero Instruct": 1.0,
    "Vero Thinking": 0.62,
    "Qwen3-VL Instruct": 0.82,
    "Qwen3-VL Thinking": 0.72,
}
MODEL_ZORDER = {
    "Vero Instruct": 5,
    "Vero Thinking": 3,
    "Qwen3-VL Instruct": 2,
    "Qwen3-VL Thinking": 1,
}
RUN_SPECS = [
    {
        "label": "Vero Instruct",
        "tokenizer": Path("/home/rebecca/bucket/models/Vero-Qwen3I-8B"),
        "run_dir": Path("/home/rebecca/lmms_eval/vero_pass128_2048_chartqa_20260601T053343Z"),
        "sample_glob": "t1v-n-7ba800a2-w-*/20260601_133400_samples_chartqa_qwen3vl_zs_pass@128_2048.jsonl",
    },
    {
        "label": "Vero Thinking",
        "tokenizer": Path("/home/rebecca/bucket/models/Vero-Qwen3I-8B"),
        "run_dir": Path("/home/rebecca/lmms_eval/vero_chartqa_thinking_pass128_2048_20260603T054914Z"),
        "sample_glob": "t1v-n-7ba800a2-w-*/20260603_134943_samples_chartqa_qwen3vl_thinking_zs_pass@128_2048.jsonl",
    },
    {
        "label": "Qwen3-VL Instruct",
        "tokenizer": Path("/home/rebecca/bucket/models/Qwen3-VL-8B-Instruct"),
        "run_dir": Path("/home/rebecca/lmms_eval/base_qwen3vl8b_pass128_2048_chartqa_20260601T103846Z"),
        "sample_glob": "t1v-n-7ba800a2-w-*/20260601_183902_samples_chartqa_qwen3vl_zs_pass@128_2048.jsonl",
    },
    {
        "label": "Qwen3-VL Thinking",
        "tokenizer": Path("/home/rebecca/bucket/models/Qwen3-VL-8B-Thinking"),
        "run_dir": Path("/home/rebecca/lmms_eval/qwen3vl8b_thinking_chartqa_thinking_pass128_2048_20260603T113659Z"),
        "sample_glob": "t1v-n-7ba800a2-w-*/20260603_193728_samples_chartqa_qwen3vl_thinking_zs_pass@128_2048.jsonl",
    },
]


def compact_number(value: float, _pos: int | None = None) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.0f}M"
    if value >= 1_000:
        return f"{value / 1_000:.0f}K"
    return f"{value:g}"


def save_with_copies(fig, output: Path, write_png: bool, write_svg: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    print(f"Wrote {output}")
    if write_png:
        png = output.with_suffix(".png")
        fig.savefig(png, dpi=220, bbox_inches="tight")
        print(f"Wrote {png}")
    if write_svg:
        svg = output.with_suffix(".svg")
        fig.savefig(svg, bbox_inches="tight")
        print(f"Wrote {svg}")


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

    files = sorted(spec["run_dir"].glob(spec["sample_glob"]))
    if not files:
        raise FileNotFoundError(f"no sample files for {spec['label']}: {spec['run_dir']}/{spec['sample_glob']}")

    tokenizer = AutoTokenizer.from_pretrained(spec["tokenizer"], trust_remote_code=True, local_files_only=True)
    lengths = []
    for path in files:
        with path.open() as f:
            for line in f:
                responses = flatten_responses(json.loads(line))
                for start in range(0, len(responses), 256):
                    chunk = responses[start : start + 256]
                    encoded = tokenizer(chunk, add_special_tokens=False, padding=False, truncation=False)
                    lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


def load_or_build_lengths(path: Path, rebuild: bool) -> dict[str, list[int]]:
    if path.exists() and not rebuild:
        with path.open() as f:
            return json.load(f)

    lengths_by_model = {}
    for spec in RUN_SPECS:
        print(f"Counting token lengths for {spec['label']}...", flush=True)
        lengths_by_model[spec["label"]] = count_lengths_for_run(spec)
        print(f"  {len(lengths_by_model[spec['label']])} completions", flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lengths_by_model) + "\n")
    print(f"Wrote {path}")
    return lengths_by_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS, help="Token stats JSON from ChartQA pass@128 runs.")
    parser.add_argument("--lengths", type=Path, default=DEFAULT_LENGTHS, help="Cached per-completion token lengths JSON.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output PDF path.")
    parser.add_argument("--rebuild-lengths", action="store_true", help="Re-tokenize sample files and rebuild the lengths cache.")
    parser.add_argument("--no-png", action="store_true", help="Do not write a PNG copy.")
    parser.add_argument("--no-svg", action="store_true", help="Do not write an SVG copy.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.stats.open() as f:
        stats = json.load(f)
    lengths_by_model = load_or_build_lengths(args.lengths, rebuild=args.rebuild_lengths)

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

    fig, (ax_dist, ax_total) = plt.subplots(
        1,
        2,
        figsize=(10.4, 4.4),
        gridspec_kw={"width_ratios": [1.65, 1.0]},
        constrained_layout=True,
    )
    fig.suptitle("ChartQA pass@128 generation token use", fontsize=15, fontweight="normal")

    max_length = max(max(lengths) for lengths in lengths_by_model.values())
    bins = np.linspace(0, np.log10(max_length), 120)
    for row in stats:
        label = row["label"]
        lengths = np.array(lengths_by_model[label], dtype=float)
        log_lengths = np.log10(np.maximum(lengths, 1.0))
        density, edges = np.histogram(log_lengths, bins=bins, density=True)
        centers = 10 ** ((edges[:-1] + edges[1:]) / 2)
        (line,) = ax_dist.plot(
            centers,
            density,
            marker=MODEL_MARKERS[label],
            linestyle=MODEL_LINESTYLES[label],
            markevery=12,
            markersize=4.0,
            linewidth=2.6 if label == "Vero Instruct" else 1.9,
            color=MODEL_COLORS[label],
            alpha=MODEL_ALPHA[label],
            zorder=MODEL_ZORDER[label],
            label=f"{label} ({row['max_new_tokens_config']})",
        )
        if label == "Vero Instruct":
            line.set_dashes((3, 2))
        ax_dist.fill_between(centers, density, color=MODEL_COLORS[label], alpha=0.045, zorder=0)

    ax_dist.set_xscale("log")
    ax_dist.set_xlim(1, max_length * 1.05)
    ax_dist.set_xlabel("completion tokens, log scale")
    ax_dist.set_ylabel("density")
    ax_dist.xaxis.set_major_formatter(FuncFormatter(compact_number))
    ax_dist.grid(True, axis="y", color="#999999", alpha=0.24, linestyle="--", linewidth=0.7)
    ax_dist.grid(True, axis="x", color="#999999", alpha=0.10, linestyle="--", linewidth=0.6)
    ax_dist.legend(loc="upper left", frameon=False, fontsize=8.8)

    labels = [row["label"].replace("Qwen3-VL ", "Qwen3\n").replace("Vero ", "Vero\n") for row in stats]
    totals_m = [row["total_completion_tokens"] / 1_000_000 for row in stats]
    bars = ax_total.bar(
        range(len(stats)),
        totals_m,
        color=[MODEL_COLORS[row["label"]] for row in stats],
        edgecolor="black",
        linewidth=0.6,
        width=0.62,
    )
    for bar, value in zip(bars, totals_m):
        ax_total.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(totals_m) * 0.015,
            f"{value:.1f}M",
            ha="center",
            va="bottom",
            fontsize=8.6,
        )

    ax_total.set_xticks(range(len(stats)))
    ax_total.set_xticklabels(labels)
    ax_total.set_ylabel("total completion tokens")
    ax_total.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:.0f}M"))
    ax_total.set_ylim(0, max(totals_m) * 1.16)
    ax_total.grid(True, axis="y", color="#999999", alpha=0.24, linestyle="--", linewidth=0.7)

    for ax in (ax_dist, ax_total):
        ax.tick_params(axis="both", labelsize=9.5, width=0.8, length=3)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_linewidth(0.8)
            ax.spines[spine].set_color("black")

    save_with_copies(fig, args.output, write_png=not args.no_png, write_svg=not args.no_svg)


if __name__ == "__main__":
    main()
