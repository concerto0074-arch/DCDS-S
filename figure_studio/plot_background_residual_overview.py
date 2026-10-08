#!/usr/bin/env python
"""Draft companion to Figure 1: background/residual decomposition with metrics."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

HIC = LinearSegmentedColormap.from_list("hic", [
    "#ffffff", "#fff5f0", "#fcbba1", "#fc9272", "#fb6a4a", "#de2d26", "#a50f15"
])
RES = LinearSegmentedColormap.from_list("res", [
    "#ffffcc", "#fed976", "#fd8d3c", "#e31a1c", "#800026"
])


def heat(ax, matrix, title, cmap):
    values = np.log1p(np.maximum(matrix, 0))
    positive = values[values > 0]
    vmax = np.percentile(positive, 99) if positive.size else 1.0
    ax.imshow(values, cmap=cmap, vmin=0, vmax=vmax, interpolation="none", aspect="equal")
    ax.set_title(title, pad=4)
    n = values.shape[0]
    ticks = np.linspace(0, n - 1, 3)
    ax.set_xticks(ticks, ["0", "2.5", "5"])
    ax.set_yticks(ticks, ["0", "2.5", "5"])
    ax.set_xlabel("Position (Mb)")
    ax.set_ylabel("Position (Mb)")


def main():
    meta = json.loads((DATA / "fig1_meta.json").read_text(encoding="utf-8"))
    mats = np.load(DATA / "fig1_matrices.npz")
    fig = plt.figure(figsize=(12.2, 6.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.9], wspace=0.38, hspace=0.48)

    for row, region in enumerate(meta["regions"]):
        key = region["key"]
        heat(fig.add_subplot(gs[row, 0]), mats[f"{key}_raw"], "Raw Hi-C", HIC)
        heat(fig.add_subplot(gs[row, 1]), mats[f"{key}_bg"], "Background (rank 20)", HIC)
        heat(fig.add_subplot(gs[row, 2]), mats[f"{key}_resid"], "Residual (Raw − B)", RES)

        ax = fig.add_subplot(gs[row, 3])
        fit = float(region["fit"])
        residual = float(region["residual_energy_pct"])
        bars = ax.bar([0, 1], [fit, residual], color=["#0072B2", "#D55E00"], width=0.62)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 1], ["Fit", "Residual\nenergy"])
        ax.set_ylabel("Percent")
        ax.set_title(region["label"], fontsize=8.5, pad=4)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        for bar, value in zip(bars, [fit, residual]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.1f}%",
                    ha="center", va="bottom", fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Hi-C Background Modeling Separates Regional Structure from Residual Variation",
                 fontsize=12, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01,
             "The background retains large-scale contact organization; the residual contains the unexplained component.",
             ha="center", fontsize=8.5)
    out = OUT / "fig_background_residual_overview.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(OUT / "fig_background_residual_overview.pdf", bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
