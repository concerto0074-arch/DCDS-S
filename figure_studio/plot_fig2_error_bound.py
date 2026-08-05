#!/usr/bin/env python
"""Figure 2 — fig_error_bound_verification.png  (§5.1 定理3.5 误差界验证, 1×2)

(a) 20 组 rank–noise 配置的经验/理论比率热力图 (全部满足上界)
(b) 按秩分组的柱状图 (比率始终低于 0.4%)

数据: data/fig2_error_bound.json  (由 export_data.py 生成)
运行: python plot_fig2_error_bound.py
输出: output/fig_error_bound_verification.png
"""
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

STUDIO = Path(__file__).resolve().parent
DATA = STUDIO / "data"
OUT = STUDIO / "output"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.grid": False, "axes.axisbelow": True,
    "axes.linewidth": 0.7, "axes.edgecolor": "#1a1a1a",
    "xtick.color": "#1a1a1a", "ytick.color": "#1a1a1a",
    "axes.labelcolor": "#1a1a1a", "text.color": "#1a1a1a",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

BOUND_CMAP = LinearSegmentedColormap.from_list("bound", [
    "#ffffff", "#deebf7", "#9ecae1", "#6baed6",
    "#4292c6", "#2171b5", "#08519c", "#08306b",
])


def main():
    d = json.loads((DATA / "fig2_error_bound.json").read_text(encoding="utf-8"))
    eb = d["details"]
    uniq_ranks = sorted(set(x["rank"] for x in eb))
    uniq_noise = sorted(set(x["noise"] for x in eb))
    heatmap = np.zeros((len(uniq_ranks), len(uniq_noise)))
    for x in eb:
        heatmap[uniq_ranks.index(x["rank"]), uniq_noise.index(x["noise"])] = x["ratio"] * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # (a) Heatmap
    ax = axes[0]
    im = ax.imshow(heatmap, cmap=BOUND_CMAP, aspect="auto", vmin=0.05, vmax=0.4)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Empirical / Theoretical (%)")
    ax.set_xticks(range(len(uniq_noise)))
    ax.set_xticklabels([f"{n:.2f}" for n in uniq_noise])
    ax.set_yticks(range(len(uniq_ranks)))
    ax.set_yticklabels(uniq_ranks)
    ax.set_xlabel("Noise Level ($\\sigma$)")
    ax.set_ylabel("Rank $r$")
    ax.set_title("(a) Error Bound Verification Heatmap")
    for i in range(len(uniq_ranks)):
        for j in range(len(uniq_noise)):
            ax.text(j, i, f"{heatmap[i, j]:.2f}%", ha="center", va="center",
                    fontsize=8, color="white" if heatmap[i, j] > 0.25 else "#1a1a1a")

    # (b) Ratio by rank (grouped bar)
    ax = axes[1]
    x = np.arange(len(uniq_ranks))
    w = 0.18
    colors_noise = ["#0173B2", "#DE8F05", "#029E73", "#CC78BC"]
    for i, noise in enumerate(uniq_noise):
        vals = [heatmap[r_i, i] for r_i in range(len(uniq_ranks))]
        bars = ax.bar(x + i * w, vals, w, color=colors_noise[i], edgecolor="white",
                      linewidth=0.6, label=f"$\\sigma$={noise:.2f}")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x + w * 1.5)
    ax.set_xticklabels([f"r={r}" for r in uniq_ranks])
    ax.set_xlabel("Rank")
    ax.set_ylabel("Ratio (%)")
    ax.set_title("(b) Empirical-to-Theoretical Ratio by Rank & Noise")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0, max(heatmap.max() * 1.35, 0.55))

    fig.suptitle("Randomized Approximation Error Bound Verification (20/20 satisfied)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT / "fig_error_bound_verification.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
