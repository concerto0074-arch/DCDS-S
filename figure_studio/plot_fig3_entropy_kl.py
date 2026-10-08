#!/usr/bin/env python
"""Plot the structural-entropy diagnostics used in Chapter 5."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fig3_entropy_kl.json"
OUT = ROOT / "output" / "fig_entropy_kl_diagnosis.png"

C_LOW = "#3F7EAB"
C_HIGH = "#C06050"
C_REG = "#607D8B"
C_TAU = "#455A64"
ORIGINAL = {
    "chr1 150-155Mb", "chr2 90-95Mb", "chr17 40-45Mb",
    "chr21 33.5-38.5Mb", "chr22 20-25Mb",
}

plt.rcParams.update({
    "font.size": 9,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    payload = json.loads(DATA.read_text(encoding="utf-8"))
    windows = payload["windows"]
    tau = 4.5
    ordered = sorted(windows, key=lambda item: item["se_rank20"])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)

    ax = axes[0]
    x = np.arange(1, len(ordered) + 1)
    se = np.array([item["se_rank20"] for item in ordered])
    colors = [C_LOW if value <= tau else C_HIGH for value in se]
    ax.vlines(x, 0, se, colors=colors, linewidth=1.2, alpha=0.85)
    ax.scatter(x, se, c=colors, s=24, edgecolors="white", linewidths=0.4, zorder=3)
    for xpos, item in zip(x, ordered):
        if item["label"] in ORIGINAL:
            ax.scatter(xpos, item["se_rank20"], marker="D", s=52,
                       facecolors="none", edgecolors="black", linewidths=0.9, zorder=4)
    ax.axhline(tau, color=C_TAU, linestyle="--", linewidth=1)
    ax.text(len(ordered), tau + 0.12, r"$\tau=4.5$", ha="right", color=C_TAU)
    ax.set_xlabel("Genomic windows sorted by SE (n = 34)")
    ax.set_ylabel("Structural entropy at rank 20")
    ax.set_title("(a) Structural-entropy distribution", fontweight="bold")
    ax.set_xlim(0, len(ordered) + 1)
    ax.grid(axis="y", alpha=0.18, linewidth=0.5)

    ax = axes[1]
    se_all = np.array([item["se_rank20"] for item in windows])
    fit_all = np.array([item["fit_rank20"] for item in windows])
    for item in windows:
        color = C_LOW if item["se_rank20"] <= tau else C_HIGH
        is_original = item["label"] in ORIGINAL
        ax.scatter(item["se_rank20"], item["fit_rank20"],
                   marker="D" if is_original else "o",
                   s=62 if is_original else 34, color=color,
                   edgecolors="black" if is_original else "white",
                   linewidths=0.7 if is_original else 0.4,
                   alpha=0.9, zorder=3)
    slope, intercept = np.polyfit(se_all, fit_all, 1)
    grid = np.linspace(se_all.min() - 0.15, se_all.max() + 0.15, 100)
    ax.plot(grid, slope * grid + intercept, "--", color=C_REG, linewidth=1.3)
    corr = payload["correlations"]["se_vs_fit"]["pearson_r"]
    ax.text(0.96, 0.94, f"Pearson $r={corr:.3f}$", transform=ax.transAxes,
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"))
    ax.set_xlabel("Structural entropy at rank 20")
    ax.set_ylabel("Reconstruction fit (%)")
    ax.set_title("(b) Structural entropy versus fit", fontweight="bold")
    ax.grid(alpha=0.15, linewidth=0.5)

    fig.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_LOW,
               markeredgecolor="white", label=r"$SE\leq\tau$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_HIGH,
               markeredgecolor="white", label=r"$SE>\tau$"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor="black", label="Original five windows"),
        Line2D([0], [0], color=C_REG, linestyle="--", label="Linear fit"),
    ], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"saved: {OUT}")


if __name__ == "__main__":
    main()
