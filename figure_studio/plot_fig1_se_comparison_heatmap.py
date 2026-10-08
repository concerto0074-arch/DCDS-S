#!/usr/bin/env python
"""Figure 1 — fig_se_comparison_heatmap.png  (§1.2 动机图, 2×3 对比热力图)

行1: chr2 90-95Mb  (SE=4.05, 低SE, Fit=91%) — 块结构清晰, 好压缩
行2: chr21 33.5-38.5Mb (SE=6.16, 高SE, Fit=42%) — 弥散, 难压缩
列:   Raw | Low-rank Background (r=20) | Residual

数据: data/fig1_matrices.npz + data/fig1_meta.json  (由 export_data.py 生成)
运行: python plot_fig1_se_comparison_heatmap.py
输出: output/fig_se_comparison_heatmap.png
"""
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
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "mathtext.fontset": "dejavusans", "figure.dpi": 150,
    "axes.linewidth": 0.7, "axes.edgecolor": "#1a1a1a",
    "axes.grid": False, "axes.axisbelow": True,
    "xtick.color": "#1a1a1a", "ytick.color": "#1a1a1a",
    "axes.labelcolor": "#1a1a1a", "text.color": "#1a1a1a",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# 接触矩阵红色顺序色（白→深红, ColorBrewer Reds, Juicebox 风格）
HIC_CMAP = LinearSegmentedColormap.from_list("loopse_hic", [
    (0.0, "#ffffff"), (0.15, "#fff5f0"), (0.35, "#fcbba1"),
    (0.55, "#fc9272"), (0.70, "#fb6a4a"), (0.85, "#de2d26"),
    (1.00, "#a50f15"),
])
# 残差图用暖色 YlOrRd 系
RESIDUAL_CMAP = LinearSegmentedColormap.from_list("residual", [
    (0, "#ffffcc"), (0.3, "#fed976"), (0.6, "#fd8d3c"),
    (0.85, "#e31a1c"), (1, "#800026"),
])


def plot_heatmap(ax, matrix, title, start_bp, res, cmap):
    mat = np.log1p(np.maximum(matrix, 0))
    nonzero = mat[mat > 0]
    vmax = np.percentile(nonzero, 99) if len(nonzero) > 0 else 1.0
    im = ax.imshow(mat, cmap=cmap, aspect="equal", interpolation="none", vmin=0, vmax=vmax)
    ax.set_title(title, fontweight="bold", pad=5)
    cbar = plt.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
    cbar.set_label("log(1 + contacts)", fontsize=7)
    cbar.ax.tick_params(labelsize=6.5)
    n = mat.shape[0]
    tick_pos = np.linspace(0, n - 1, 4)
    tick_labels = [f"{(start_bp + t * res) / 1e6:.1f}" for t in tick_pos]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_labels)
    ax.set_xlabel("Genomic Position (Mb)", fontsize=8)
    ax.set_ylabel("Genomic Position (Mb)", fontsize=8)


def main():
    import json
    meta = json.loads((DATA / "fig1_meta.json").read_text(encoding="utf-8"))
    mats = np.load(DATA / "fig1_matrices.npz")
    res = meta["resolution"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    col_labels = ["Raw Hi-C", "Low-rank Background (r=20)", "Residual (Raw − B)"]
    cmaps = [HIC_CMAP, HIC_CMAP, RESIDUAL_CMAP]

    for row, r in enumerate(meta["regions"]):
        matrices = [mats[f"{r['key']}_raw"], mats[f"{r['key']}_bg"], mats[f"{r['key']}_resid"]]
        for col, (mat, cmap, clabel) in enumerate(zip(matrices, cmaps, col_labels)):
            ax = axes[row, col]
            letter = chr(97 + row * 3 + col)
            if col == 1:
                title = f"({letter}) {clabel}\nFit={r['fit']:.1f}%, SE={r['se']:.2f}"
            elif col == 0:
                title = f"({letter}) {clabel}\n{r['label']}"
            else:
                title = f"({letter}) {clabel}\nResidual energy: {r['residual_energy_pct']:.1f}%"
            plot_heatmap(ax, mat, title, r["start"], res, cmap)

    fig.text(0.02, 0.72, "Low SE\n(Easy to compress)", fontsize=10,
             fontweight="bold", ha="center", va="center", rotation=90,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor="#4caf50"))
    fig.text(0.02, 0.28, "High SE\n(Hard to compress)", fontsize=10,
             fontweight="bold", ha="center", va="center", rotation=90,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee", edgecolor="#f44336"))
    fig.suptitle(
        "Spatial Heterogeneity of Compressibility Motivates Adaptive Rank Selection",
        fontsize=13, y=0.98,
    )
    plt.tight_layout(rect=[0.04, 0, 1, 0.95])

    out = OUT / "fig_se_comparison_heatmap.png"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
