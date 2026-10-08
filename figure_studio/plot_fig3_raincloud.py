"""Raincloud-style diagnostic for the 34-window GM12878 scan.

This is an exploratory candidate for Section 5.3. It shows the distributions
of SE and rank-20 fit under the already-defined threshold tau; it does not
introduce a new grouping or infer causality.
"""
from pathlib import Path

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fig3_entropy_kl.json"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

COLORS = {"low": "#0072B2", "high": "#D55E00"}
LABELS = {"low": r"SE $\leq\tau$", "high": r"SE $>\tau$"}


def _raincloud(ax, values_by_group, ylabel, xlim=None):
    groups = ["low", "high"]
    positions = np.arange(1, len(groups) + 1, dtype=float)
    rng = np.random.default_rng(20260814)
    parts = ax.violinplot(
        [values_by_group[g] for g in groups],
        positions=positions,
        vert=False,
        widths=0.70,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, group in zip(parts["bodies"], groups):
        body.set_facecolor(COLORS[group])
        body.set_edgecolor(COLORS[group])
        body.set_alpha(0.35)
        body.set_linewidth(0.8)

    ax.boxplot(
        [values_by_group[g] for g in groups],
        vert=False,
        positions=positions,
        widths=0.18,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": "#222222", "linewidth": 0.8},
        medianprops={"color": "#222222", "linewidth": 1.0},
        whiskerprops={"color": "#222222", "linewidth": 0.8},
        capprops={"color": "#222222", "linewidth": 0.8},
    )
    for y, group in zip(positions, groups):
        vals = np.asarray(values_by_group[group])
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(vals, np.full_like(vals, y) + jitter, s=13,
                   color=COLORS[group], edgecolor="white", linewidth=0.45,
                   alpha=0.85, zorder=4)
        ax.text(0.99, y, f"n={len(vals)}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8, color="#333333")
    ax.set_yticks(positions, [LABELS[g] for g in groups])
    ax.set_xlabel(ylabel)
    if xlim:
        ax.set_xlim(*xlim)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    tau = float(data["tau"])
    windows = data["windows"]
    groups = {"low": [], "high": []}
    fits = {"low": [], "high": []}
    for row in windows:
        group = "low" if row["se_rank20"] <= tau else "high"
        groups[group].append(float(row["se_rank20"]))
        fits[group].append(float(row["fit_rank20"]))

    fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.9), sharex=False,
                             gridspec_kw={"hspace": 0.42})
    _raincloud(axes[0], groups, "Structural entropy (SE)", xlim=(2.0, 5.8))
    axes[0].set_title("(a) Structural-entropy distribution", loc="left",
                      fontsize=10, fontweight="bold")
    axes[0].axvline(tau, color="#444444", linestyle="--", linewidth=0.9)
    axes[0].text(tau + 0.04, 2.48, r"$\tau=4.5$", fontsize=8, color="#444444")

    _raincloud(axes[1], fits, "Rank-20 fit (%)", xlim=(30, 105))
    axes[1].set_title("(b) Fit distribution at the common reference rank",
                      loc="left", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Relative reconstruction fit (%)")

    fig.text(0.01, 0.01,
             "GM12878, 34 windows; groups are defined only by the prespecified SE threshold.",
             fontsize=7.5, color="#444444")
    fig.savefig(OUT / "fig3_raincloud_diagnostic.png", dpi=400,
                bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig3_raincloud_diagnostic.pdf", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(OUT / "fig3_raincloud_diagnostic.png")


if __name__ == "__main__":
    main()
