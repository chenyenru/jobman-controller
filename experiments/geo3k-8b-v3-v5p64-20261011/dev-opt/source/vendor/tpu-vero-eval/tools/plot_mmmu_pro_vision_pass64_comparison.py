#!/usr/bin/env python3
"""Plot MMMU Pro Vision pass@64 comparison across completed runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


RUNS = {
    "Qwen3-VL Instruct": Path(
        "/home/rebecca/lmms_eval/qwen3vl8b_instruct_mmmu_pro_vision_pass64_20260603T223058Z/merged_results.json"
    ),
    "Vero 8I": Path("/home/rebecca/lmms_eval/vero_8i_mmmu_pro_vision_pass64_20260604T194553Z/merged_results.json"),
    "Qwen3-VL Thinking": Path(
        "/home/rebecca/lmms_eval/qwen3vl8b_thinking_mmmu_pro_vision_pass64_20260605T231124Z/merged_results.json"
    ),
    "Vero 8T": Path("/home/rebecca/lmms_eval/vero_8t_mmmu_pro_vision_pass64_20260608T015312Z/merged_results.json"),
}

PASS_KS = [1, 3, 5, 10, 16, 32, 64]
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


def load_metrics(path: Path) -> tuple[dict[str, float], int, int]:
    with path.open() as f:
        data = json.load(f)
    if len(data) != 1:
        raise ValueError(f"Expected one task in {path}, found {list(data)}")
    result = next(iter(data.values()))
    return result["metrics"], result.get("n_samples", 0), result.get("n_hosts", 0)


def pct(value: float, _pos: int) -> str:
    return f"{int(value)}"


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
        }
    )

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    summary_rows = []

    for label, path in RUNS.items():
        metrics, n_samples, n_hosts = load_metrics(path)
        ys = [100 * metrics[f"pass@{k}"] for k in PASS_KS]
        summary_rows.append((label, n_samples, n_hosts, 100 * metrics["mmmu_acc"], *ys))
        ax.plot(
            PASS_KS,
            ys,
            marker=MARKERS[label],
            markersize=4.8,
            linewidth=2.0,
            color=COLORS[label],
            label=label,
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(PASS_KS)
    ax.set_xticklabels([str(k) for k in PASS_KS])
    ax.set_xlabel("k")
    ax.set_ylabel("pass@k (%)")
    ax.set_title("MMMU Pro Vision pass@64", loc="left", fontsize=12, fontweight="normal", pad=8)
    ax.set_ylim(15, 90)
    ax.yaxis.set_major_locator(FixedLocator([20, 30, 40, 50, 60, 70, 80, 90]))
    ax.yaxis.set_major_formatter(FuncFormatter(pct))
    ax.grid(True, axis="y", color="#999999", alpha=0.22, linestyle="--", linewidth=0.7)
    ax.grid(True, axis="x", color="#999999", alpha=0.10, linestyle="--", linewidth=0.6)
    ax.tick_params(axis="both", width=0.8, length=3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.8)
        ax.spines[spine].set_color("black")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dddddd", facecolor="white")

    output = Path("/home/rebecca/lmms_eval/mmmu_pro_vision_pass64_comparison.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")

    csv_path = output.with_suffix(".csv")
    header = ["model", "n_samples", "n_hosts", "mmmu_acc"] + [f"pass@{k}" for k in PASS_KS]
    lines = [",".join(header)]
    for row in summary_rows:
        label, n_samples, n_hosts, *values = row
        lines.append(",".join([label, str(n_samples), str(n_hosts), *[f"{v:.4f}" for v in values]]))
    csv_path.write_text("\n".join(lines) + "\n")

    print(f"Wrote {output}")
    print(f"Wrote {output.with_suffix('.png')}")
    print(f"Wrote {output.with_suffix('.svg')}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
