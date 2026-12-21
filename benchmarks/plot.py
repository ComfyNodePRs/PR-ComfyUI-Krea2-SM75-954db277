"""Rebuild the English comparison figures from the recorded benchmark data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "turing-utils-comparison.json").read_text(encoding="utf-8"))
EXPERIMENTS = {item["id"]: item for item in DATA["experiments"]}
LABELS = {
    "stock": "Native (our W4A4)",
    "ours": "Krea2-SM75",
    "turing-w8a8": "Turing W8A8",
    "turing-sage": "Turing Sage",
    "turing-sdpa": "Turing SDPA",
}
COLORS = {
    "stock": "#59677a",
    "ours": "#176b9b",
    "turing-w8a8": "#c36a20",
    "turing-sage": "#d79543",
    "turing-sdpa": "#7f8e98",
}


def seconds(experiment, mode, size):
    return EXPERIMENTS[experiment]["variants"][mode]["summary"][size]["job_median_seconds"]


def style(axis, grid_axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#aeb6bf")
    axis.set_axisbelow(True)
    axis.grid(axis=grid_axis, alpha=0.18)
    axis.tick_params(length=0)


def draw_moody():
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.5, 5.3), gridspec_kw={"width_ratios": [1, 1.15]}
    )
    fig.suptitle("Krea 2 Moody v4 W4A4 | RTX 2070 Super 8 GiB", fontsize=18, fontweight="bold")
    size = "896x1152"
    modes = sorted(LABELS, key=lambda mode: seconds("primary-moody", mode, size))
    values = [seconds("primary-moody", mode, size) for mode in modes]
    left.barh(
        [LABELS[mode] for mode in modes],
        values,
        color=[COLORS[mode] for mode in modes],
        height=0.6,
    )
    left.invert_yaxis()
    left.set_title("896 × 1152 | median of 3 warm runs", fontsize=12, pad=13)
    left.set_xlabel("Full job time (s)")
    left.set_xlim(0, max(values) * 1.34)
    for index, (mode, value) in enumerate(zip(modes, values)):
        warm_runs = [
            row for row in EXPERIMENTS["primary-moody"]["variants"][mode]["runs"]
            if not row["warmup"] and row["size"] == size
        ]
        matches = sum(row["rgb_exact_vs_stock"] for row in warm_runs)
        fidelity = "Native reference" if mode == "stock" else f"{matches}/{len(warm_runs)} exact RGB"
        left.text(value + 0.18, index - 0.08, f"{value:.2f} s", va="center", fontweight="bold")
        left.text(value + 0.18, index + 0.19, fidelity, va="center", fontsize=8, color="#45515f")
    style(left, "x")

    sizes = ["896x1152", "1232x1632", "1504x2000"]
    for mode in ("stock", "ours", "turing-w8a8"):
        values = [
            seconds("primary-moody", mode, sizes[0]),
            seconds("scale-moody", mode, sizes[1]),
            seconds("scale-moody", mode, sizes[2]),
        ]
        right.plot(
            [1, 2, 3], values, marker="o", markersize=7, lw=2.2,
            color=COLORS[mode], label=LABELS[mode],
        )
        right.annotate(
            f"{values[2]:.2f}", (3, values[2]), xytext=(8, 0), textcoords="offset points",
            va="center", color=COLORS[mode], fontweight="bold",
        )
    right.set_title("Resolution scaling | measured warm times", fontsize=12, pad=13)
    right.set_xlabel("Resolution")
    right.set_ylabel("Full job time (s)")
    right.set_xticks([1, 2, 3], ["896×1152", "1232×1632", "1504×2000"])
    right.set_xlim(0.9, 3.25)
    right.set_ylim(bottom=0)
    right.legend(loc="upper left", frameon=False, fontsize=10)
    style(right, "y")
    fig.text(
        0.5, 0.04,
        "Same lab-converted W4A4 weights, prompt, 8 steps, CFG 1, Euler / Simple.\n"
        "The 1 MP point is the median of 3 warm runs. At 2 MP and 3 MP, one matched warm seed (27001).",
        ha="center", fontsize=10, color="#45515f",
    )
    fig.subplots_adjust(left=0.15, right=0.96, bottom=0.19, top=0.82, wspace=0.36)
    fig.savefig(ROOT / "images/moody-timing.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_prompt_length():
    data = DATA["prompt_length_comparison"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.4, 1]})
    fig.suptitle("Krea 2 Turbo v4 W4A4 | 896 × 1152", fontsize=18, fontweight="bold")
    modes = ["stock", "ours", "turing-w8a8"]
    x = np.arange(len(modes))
    for offset, kind, color, label in (
        (-0.19, "short", "#8b99a7", "42 positive tokens"),
        (0.19, "long", "#176b9b", "638 positive tokens"),
    ):
        times = [data["modes"][mode][kind + "_seconds"] for mode in modes]
        bars = left.bar(x + offset, times, width=0.36, color=color, label=label)
        left.bar_label(bars, labels=[f"{t:.2f}" for t in times], padding=4, fontsize=10)
    left.set_title("Full job time", fontsize=12)
    left.set_xticks(x, [LABELS[mode] for mode in modes])
    left.set_ylabel("Seconds")
    left.set_ylim(0, 28)
    left.legend(frameon=False, loc="upper center", ncol=2, fontsize=10)
    style(left, "y")

    fidelity = [data["short_fidelity"]["median_ssim"], data["long_fidelity"]["median_ssim"]]
    right.plot([0, 1], [1, 1], marker="o", markersize=7, lw=2.2, color=COLORS["ours"], label="Krea2-SM75")
    right.plot([0, 1], fidelity, marker="o", markersize=7, lw=2.2, color=COLORS["turing-w8a8"], label="Turing W8A8")
    for index, value in enumerate(fidelity):
        right.annotate(
            f"{value:.3f}", (index, value), xytext=(0, -17), textcoords="offset points",
            ha="center", color=COLORS["turing-w8a8"], fontweight="bold",
        )
    right.annotate("1.000 at both lengths", (0.5, 1), xytext=(0, 8), textcoords="offset points", ha="center", color=COLORS["ours"])
    right.set_title("Fidelity to the matching native image", fontsize=12)
    right.set_ylabel("Median RGB SSIM")
    right.set_xticks([0, 1], ["42 tokens", "638 tokens"])
    right.set_ylim(0, 1.12)
    right.set_xlim(-0.2, 1.2)
    right.legend(frameon=False, loc="lower left", fontsize=10)
    style(right, "y")
    fig.text(
        0.5, 0.035,
        "Same lab-converted W4A4 weights, settings and shared seeds 27001 / 27002. Negative prompt also changed (CFG 1).\n"
        "Each prompt has its own native RGB reference. Conditioning is cached for measured jobs.",
        ha="center", fontsize=10, color="#45515f",
    )
    fig.tight_layout(rect=(0.02, 0.13, 0.98, 0.91))
    fig.savefig(ROOT / "images/turbo-prompt-length.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_moody()
    draw_prompt_length()
