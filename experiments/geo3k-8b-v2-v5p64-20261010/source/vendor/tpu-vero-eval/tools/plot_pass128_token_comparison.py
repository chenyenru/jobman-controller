#!/usr/bin/env python3
"""Plot ChartQA pass@128 results with each model's generation budget.

The defaults point at the completed ChartQA runs under /home/rebecca/lmms_eval.
The figure style follows the ZLab figure guide: vector-first output, clean
Arial/Helvetica text, faint dashed grids, sharp bars, and round percentage
ticks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


DEFAULT_RUNS = {
    "Vero Instruct, 2048": Path("/home/rebecca/lmms_eval/vero_pass128_2048_chartqa_20260601T053343Z/merged_results.json"),
    "Vero Thinking, 16384": Path(
        "/home/rebecca/lmms_eval/vero_chartqa_thinking_pass128_2048_20260603T054914Z/merged_results_rescored.json"
    ),
    "Base Qwen3-VL, 2048": Path("/home/rebecca/lmms_eval/base_qwen3vl8b_pass128_2048_chartqa_20260601T103846Z/merged_results.json"),
    "Qwen3-VL Thinking, 16384": Path(
        "/home/rebecca/lmms_eval/qwen3vl8b_thinking_chartqa_thinking_pass128_2048_20260603T113659Z/merged_results_rescored.json"
    ),
}

PASS_KS = [1, 3, 5, 10, 16, 32, 64, 128]
MODEL_LABELS = ["Vero Instruct", "Vero Thinking", "Base Qwen3-VL", "Qwen3-VL Thinking"]
RUN_LABEL_BY_MODEL = {
    "Vero Instruct": "Vero Instruct, 2048",
    "Vero Thinking": "Vero Thinking, 16384",
    "Base Qwen3-VL": "Base Qwen3-VL, 2048",
    "Qwen3-VL Thinking": "Qwen3-VL Thinking, 16384",
}
DISPLAY_LABEL_BY_MODEL = {
    "Vero Instruct": "Vero Instruct (2048)",
    "Vero Thinking": "Vero Thinking (16384)",
    "Base Qwen3-VL": "Qwen3-VL Instruct (2048)",
    "Qwen3-VL Thinking": "Qwen3-VL Thinking (16384)",
}
MODEL_COLORS = {
    "Vero Instruct": "#483e8c",
    "Vero Thinking": "#008a7a",
    "Base Qwen3-VL": "#1b76d2",
    "Qwen3-VL Thinking": "#dc8969",
}
MODEL_MARKERS = {
    "Vero Instruct": "o",
    "Vero Thinking": "s",
    "Base Qwen3-VL": "^",
    "Qwen3-VL Thinking": "D",
}
ACCENT_COLOR = "#000000"
RUNTIME_COLORS = {
    "Preparation": "#483e8c",
    "Inference": "#1b76d2",
    "Other": "#dc8969",
}
BROKEN_LOW_MAX = 2.0
BROKEN_HIGH_MIN = 80.0
BROKEN_LOW_DISPLAY_MAX = 8.0
BROKEN_HIGH_DISPLAY_MIN = 18.0


def load_result(path: Path) -> dict:
    with path.open() as f:
        data = json.load(f)
    if len(data) != 1:
        raise ValueError(f"Expected one task in {path}, found {list(data)}")
    result = next(iter(data.values()))
    if "timing" not in result and path.name == "merged_results_rescored.json":
        merged_path = path.with_name("merged_results.json")
        if merged_path.exists():
            result = dict(result)
            result["timing"] = load_result(merged_path)["timing"]
    return result


def load_metrics(path: Path) -> dict[str, float]:
    return load_result(path)["metrics"]


def percent_formatter(value: float, _pos: int) -> str:
    return f"{int(value)}"


def compress_short_budget_axis(value: float) -> float:
    """Compress the empty 2-80% band for max_new_tokens=16 panels."""
    if value <= BROKEN_LOW_MAX:
        return value / BROKEN_LOW_MAX * BROKEN_LOW_DISPLAY_MAX
    if value >= BROKEN_HIGH_MIN:
        return BROKEN_HIGH_DISPLAY_MIN + (value - BROKEN_HIGH_MIN) / (100 - BROKEN_HIGH_MIN) * (
            100 - BROKEN_HIGH_DISPLAY_MIN
        )
    return BROKEN_LOW_DISPLAY_MAX + (value - BROKEN_LOW_MAX) / (BROKEN_HIGH_MIN - BROKEN_LOW_MAX) * (
        BROKEN_HIGH_DISPLAY_MIN - BROKEN_LOW_DISPLAY_MAX
    )


def transform_scores(values: list[float], axis_mode: str) -> list[float]:
    if axis_mode == "broken16":
        return [compress_short_budget_axis(value) for value in values]
    return values


def style_score_axis(ax, axis_mode: str) -> None:
    if axis_mode == "broken16":
        ticks = [0, 1, 80, 90, 100]
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_locator(FixedLocator([compress_short_budget_axis(value) for value in ticks]))
        ax.set_yticklabels([str(value) for value in ticks])
        ax.text(
            -0.055,
            (BROKEN_LOW_DISPLAY_MAX + BROKEN_HIGH_DISPLAY_MIN) / 2,
            "//",
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=10,
            color="black",
            clip_on=False,
        )
    elif axis_mode == "zoom50":
        ax.set_ylim(50, 100)
        ax.yaxis.set_major_locator(FixedLocator([50, 60, 70, 80, 90, 100]))
        ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    elif axis_mode == "zoom80":
        ax.set_ylim(80, 100)
        ax.yaxis.set_major_locator(FixedLocator([80, 85, 90, 95, 100]))
        ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    else:
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
        ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.grid(True, axis="y", color="#999999", alpha=0.22, linestyle="--", linewidth=0.7)
    ax.grid(True, axis="x", color="#999999", alpha=0.10, linestyle="--", linewidth=0.6)
    ax.tick_params(axis="both", labelsize=10, width=0.8, length=3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.8)
        ax.spines[spine].set_color("black")


def add_passk_panel(
    ax,
    runs: dict[str, dict[str, float]],
    suffix: str,
    title: str,
) -> None:
    axis_mode = "zoom80"
    for model in MODEL_LABELS:
        metrics = runs[RUN_LABEL_BY_MODEL[model]]
        ys_raw = [100 * metrics[f"pass@{k}{suffix}"] for k in PASS_KS]
        ys = transform_scores(ys_raw, axis_mode)
        ax.plot(
            PASS_KS,
            ys,
            marker=MODEL_MARKERS[model],
            linewidth=2.0,
            markersize=4.2,
            color=MODEL_COLORS[model],
            label=DISPLAY_LABEL_BY_MODEL[model],
        )
    if title:
        ax.set_title(title, loc="left", fontsize=12, fontweight="normal", pad=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(PASS_KS)
    ax.set_xticklabels([str(k) for k in PASS_KS])
    ax.set_xlabel("k")
    ax.set_ylabel("pass@k (%)")
    style_score_axis(ax, axis_mode)


def add_relaxed_panel(ax, runs: dict[str, dict[str, float]], title: str) -> None:
    axis_mode = "zoom80"
    labels = ["Overall", "Human", "Augmented"]
    keys = ["relaxed_overall", "relaxed_human_split", "relaxed_augmented_split"]
    models = MODEL_LABELS
    width = 0.22 if len(models) == 3 else 0.28
    offsets = [(i - (len(models) - 1) / 2) * width for i in range(len(models))]
    xs = list(range(len(labels)))

    for offset, model in zip(offsets, models):
        label = RUN_LABEL_BY_MODEL[model]
        raw_values = [100 * runs[label][key] for key in keys]
        values = transform_scores(raw_values, axis_mode)
        bars = ax.bar(
            [x + offset for x in xs],
            values,
            width=width,
            color=MODEL_COLORS[model],
            edgecolor="black",
            linewidth=0.6,
            label=DISPLAY_LABEL_BY_MODEL[model],
            )
        for bar, raw_value, value in zip(bars, raw_values, values):
            label_inside = value > 12
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value - 1.2 if label_inside else min(value + 2.0, 98.0),
                f"{raw_value:.1f}",
                ha="center",
                va="top" if label_inside else "bottom",
                fontsize=6.2 if len(models) > 3 else 7,
                rotation=90,
                color="white" if label_inside else "black",
            )

    ax.set_title(title, loc="left", fontsize=12, fontweight="normal", pad=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("pass@k (%)")
    style_score_axis(ax, axis_mode)


def save_with_copies(fig, output: Path, write_png: bool, write_svg: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    if write_png:
        fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    if write_svg:
        fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    print(f"Wrote {output}")
    if write_png:
        print(f"Wrote {output.with_suffix('.png')}")
    if write_svg:
        print(f"Wrote {output.with_suffix('.svg')}")


def add_runtime_figure(results: dict[str, dict], output: Path, write_png: bool, write_svg: bool) -> None:
    result_keys = [key for key in DEFAULT_RUNS if key in results]
    labels = [key.replace("Qwen3-VL ", "Qwen3\n").replace("Base Qwen3-VL", "Base").replace(", ", "\n") for key in result_keys]
    prep_hours = []
    inference_hours = []
    other_hours = []

    for key in result_keys:
        timing = results[key]["timing"]
        total = timing["total_walltime_seconds"] / 3600
        prep = timing["preparation_time_seconds"] / 3600
        inference = timing["inference_time_seconds"] / 3600
        other = max(total - prep - inference, 0)
        prep_hours.append(prep)
        inference_hours.append(inference)
        other_hours.append(other)

    fig, ax = plt.subplots(figsize=(6.6, 3.8), constrained_layout=True)
    fig.suptitle("ChartQA pass@128 runtime comparison", fontsize=14, fontweight="normal", color=ACCENT_COLOR)
    xs = list(range(len(labels)))
    width = 0.58

    ax.bar(xs, prep_hours, width=width, color=RUNTIME_COLORS["Preparation"], edgecolor="black", linewidth=0.6, label="Preparation")
    ax.bar(
        xs,
        inference_hours,
        bottom=prep_hours,
        width=width,
        color=RUNTIME_COLORS["Inference"],
        edgecolor="black",
        linewidth=0.6,
        label="Inference",
    )
    bottoms = [prep + inference for prep, inference in zip(prep_hours, inference_hours)]
    ax.bar(
        xs,
        other_hours,
        bottom=bottoms,
        width=width,
        color=RUNTIME_COLORS["Other"],
        edgecolor="black",
        linewidth=0.6,
        label="Other",
    )

    totals = [prep + inference + other for prep, inference, other in zip(prep_hours, inference_hours, other_hours)]
    for x, total in zip(xs, totals):
        ax.text(x, total + 0.08, f"{total:.2f}h", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Wall time (hours)")
    ax.set_ylim(0, max(totals) * 1.18)
    ax.grid(True, axis="y", color="#999999", alpha=0.22, linestyle="--", linewidth=0.7)
    ax.tick_params(axis="both", labelsize=10, width=0.8, length=3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.8)
        ax.spines[spine].set_color("black")
    ax.legend(loc="upper left", frameon=False, ncol=3, bbox_to_anchor=(0, 1.02))

    save_with_copies(fig, output, write_png=write_png, write_svg=write_svg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/rebecca/lmms_eval/pass128_token_comparison.pdf"),
        help="Output path. PDF is recommended for plots; PNG and SVG copies are also written by default.",
    )
    parser.add_argument(
        "--runtime-output",
        type=Path,
        default=Path("/home/rebecca/lmms_eval/pass128_runtime_comparison.pdf"),
        help="Output path for the runtime comparison plot.",
    )
    parser.add_argument("--no-png", action="store_true", help="Do not write a PNG copy.")
    parser.add_argument("--no-svg", action="store_true", help="Do not write an SVG copy.")
    for label, path in DEFAULT_RUNS.items():
        arg = "--" + label.lower().replace(", ", "-").replace(" ", "-")
        parser.add_argument(arg, dest=arg[2:].replace("-", "_"), type=Path, default=path, help=f"Merged results for {label}.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = {
        label: getattr(args, label.lower().replace(", ", "-").replace(" ", "-").replace("-", "_"))
        for label in DEFAULT_RUNS
    }
    results = {label: load_result(path) for label, path in paths.items()}
    runs = {label: result["metrics"] for label, result in results.items()}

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
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    fig.set_constrained_layout_pads(h_pad=0.08, hspace=0.08, w_pad=0.04, wspace=0.04)
    fig.suptitle(
        "ChartQA pass@128 by model generation budget",
        fontsize=16,
        fontweight="normal",
        color=ACCENT_COLOR,
    )

    add_passk_panel(ax, runs, "", "")

    ax.legend(
        loc="upper left",
        ncol=1,
        frameon=False,
    )

    save_with_copies(fig, args.output, write_png=not args.no_png, write_svg=not args.no_svg)
    add_runtime_figure(results, args.runtime_output, write_png=not args.no_png, write_svg=not args.no_svg)


if __name__ == "__main__":
    main()
