"""Figures for docs/progress_1.md.

Values come from docs/experiments.md (Experiments 7-9) and, for the parallel
breakdown, from the BFCL result/score files (classified by hand-checked
rules: see docs/progress_1.md, Finding 4).

    python scripts/make_progress_1_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"

# Categorical slots 1-3 (validated together): one color per quantizer,
# used for that quantizer in every figure.
RTN, AWQ, GPTQ = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID, BF16 = "#191919", "#666666", "#e6e6e6", "#8c8c8c"

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": "#c8c8c8",
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#fcfcfc",
        "axes.facecolor": "#fcfcfc",
        "savefig.facecolor": "#fcfcfc",
    }
)


def _bar_labels(ax, bars, fmt="{:.0f}", inside=False):
    for bar in bars:
        h = bar.get_height()
        y = h - 2 if inside else h + 1
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            fmt.format(h),
            ha="center",
            va="top" if inside else "bottom",
            fontsize=8.5,
            color=TEXT,
        )


def fig_percent_of_bf16() -> None:
    """Before vs after KD, each quantizer as % of BF16 (averaged per benchmark)."""
    benchmarks = ["HellaSwag", "MMLU", "IFEval", "BFCL"]
    before = {
        "RTN": [75.76, 68.67, 66.45, 2.56],
        "AWQ": [87.61, 83.68, 83.52, 62.39],
        "GPTQ": [85.23, 80.81, 89.14, 50.79],
    }
    after = {
        "RTN": [92.49, 88.51, 91.49, 94.52],
        "AWQ": [92.47, 89.95, 88.73, 95.89],
        "GPTQ": [91.24, 87.84, 91.52, 79.51],
    }
    colors = {"RTN": RTN, "AWQ": AWQ, "GPTQ": GPTQ}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = np.arange(len(benchmarks))
    width = 0.26
    for ax, data, title in zip(axes, (before, after), ("Before recovery", "After OpenHermes-10k KD")):
        for i, (name, values) in enumerate(data.items()):
            bars = ax.bar(
                x + (i - 1) * width,
                values,
                width - 0.03,
                color=colors[name],
                label=name,
                zorder=3,
            )
            _bar_labels(ax, bars)
        ax.axhline(100, color=BF16, linestyle="--", linewidth=1.2, zorder=2)
        ax.text(len(benchmarks) - 0.5, 101, "BF16", color=TEXT_2, fontsize=9, ha="right", va="bottom")
        ax.set_xticks(x, benchmarks)
        ax.set_title(title, loc="left", color=TEXT, fontsize=12)
        ax.set_ylim(0, 112)
        ax.yaxis.grid(True, color=GRID, zorder=0)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Score as % of BF16")
    axes[0].legend(frameon=False, loc="lower left", ncols=3, bbox_to_anchor=(0, 1.08))
    fig.text(
        0.01,
        0.01,
        "BFCL = mean of 5 call-required categories (live_irrelevance excluded).",
        fontsize=8.5,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "p1_fig1_percent_of_bf16.png", dpi=200)
    plt.close(fig)


def fig_bfcl_categories_after_kd() -> None:
    """BFCL per call-required category after KD, next to BF16."""
    categories = ["simple_python", "multiple", "parallel", "live_simple", "live_multiple"]
    bf16 = [95.25, 93.00, 92.50, 79.46, 76.45]
    data = {
        "BF16": (bf16, BF16),
        "RTN + KD": ([94.25, 92.50, 86.50, 72.09, 68.76], RTN),
        "AWQ + KD": ([93.75, 93.00, 83.50, 75.58, 73.12], AWQ),
        "GPTQ + KD": ([92.00, 91.50, 26.50, 67.44, 68.09], GPTQ),
    }
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(categories))
    width = 0.2
    for i, (name, (values, color)) in enumerate(data.items()):
        bars = ax.bar(x + (i - 1.5) * width, values, width - 0.03, color=color, label=name, zorder=3)
        _bar_labels(ax, bars)
    ax.set_xticks(x, categories)
    ax.set_ylabel("Official BFCL accuracy (%)")
    ax.set_ylim(0, 108)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.set_title("BFCL after OpenHermes-10k KD, by category", loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, loc="lower left", ncols=4, bbox_to_anchor=(0, 1.06))
    fig.tight_layout()
    fig.savefig(OUT / "p1_fig2_bfcl_categories_after_kd.png", dpi=200)
    plt.close(fig)


def fig_parallel_outcomes() -> None:
    """What happens to the 200 BFCL parallel cases, per model."""
    models = ["AWQ", "GPTQ", "AWQ + KD", "GPTQ + KD"]
    segments = {
        "Correct": ([36, 35, 167, 53], "#4d4d4d"),
        "Wrong function or arguments": ([5, 23, 12, 5], "#6a4ce2"),
        "Last call not closed": ([52, 89, 10, 14], "#f2a600"),
        "Later call not opened": ([32, 14, 1, 105], "#ee7fac"),
        "Other format failure": ([75, 39, 10, 23], "#cfcfcf"),
    }
    fig, ax = plt.subplots(figsize=(11, 3.6))
    y = np.arange(len(models))[::-1]
    left = np.zeros(len(models))
    for label, (counts, color) in segments.items():
        counts = np.array(counts)
        ax.barh(y, counts, left=left, color=color, label=label, height=0.62,
                edgecolor="#fcfcfc", linewidth=2, zorder=3)
        for yi, l, c in zip(y, left, counts):
            if c >= 12:
                ink = "#ffffff" if color in ("#4d4d4d", "#6a4ce2") else TEXT
                ax.text(l + c / 2, yi, str(c), ha="center", va="center", fontsize=9, color=ink, zorder=4)
        left += counts
    ax.set_yticks(y, models)
    ax.set_xlim(0, 200)
    ax.set_xlabel("BFCL parallel cases (out of 200)")
    ax.tick_params(axis="y", length=0)
    ax.set_title("BFCL parallel: how each output was scored", loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, loc="lower left", ncols=3, bbox_to_anchor=(0, 1.08), fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "p1_fig3_parallel_outcomes.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_percent_of_bf16()
    fig_bfcl_categories_after_kd()
    fig_parallel_outcomes()
    print(f"Saved figures to {OUT}")
