#!/usr/bin/env python
"""Figure 2 — empirical HOOI-plus-tail reference-scale comparison.

(a) 20 组 rank–noise 配置的经验/理论比率热力图
(b) Ratios grouped by rank (approximately 17--28%).

Data: data/results/tensor_math/rtucker_error_bound_verification.json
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
    "font.size": 9, "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "STSong", "Arial"],
    "mathtext.fontset": "stix",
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
    source = STUDIO.parent / "data" / "results" / "tensor_math" / "rtucker_error_bound_verification.json"
    d = json.loads(source.read_text(encoding="utf-8"))
    eb = d["details"]
    uniq_ranks = sorted(set(x["rank"] for x in eb))
    uniq_noise = sorted(set(x["noise"] for x in eb))
    heatmap = np.zeros((len(uniq_ranks), len(uniq_noise)))
    for x in eb:
        heatmap[uniq_ranks.index(x["rank"]), uniq_noise.index(x["noise"])] = x["ratio"] * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    im = ax.imshow(heatmap, cmap=BOUND_CMAP, aspect="auto", vmin=15, vmax=30)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Empirical / Reference (%)")
    ax.set_xticks(range(len(uniq_noise)))
    ax.set_xticklabels([f"{n:.2f}" for n in uniq_noise])
    ax.set_yticks(range(len(uniq_ranks)))
    ax.set_yticklabels(uniq_ranks)
    ax.set_xlabel("Noise Level ($\\sigma$)")
    ax.set_ylabel("Rank $r$")
    ax.set_title("(a) Empirical-to-reference ratio")
    for i in range(len(uniq_ranks)):
        for j in range(len(uniq_noise)):
            ax.text(j, i, f"{heatmap[i, j]:.2f}%", ha="center", va="center",
                    fontsize=8, color="white" if heatmap[i, j] > 23 else "#1a1a1a")

    ax = axes[1]
    x = np.arange(len(uniq_ranks)) * 3.0  # 组间距适中
    bar_width = 0.62  # 加宽柱子到可容纳横向数字的宽度
    slot = 0.62  # 四柱等距紧凑排列
    colors_noise = ["#0173B2", "#DE8F05", "#029E73", "#CC78BC"]
    # 根据柱子深浅自动分配文字颜色（深色柱白字，浅色柱黑字）
    text_colors = ["#ffffff", "#1a1a1a", "#1a1a1a", "#1a1a1a"]  # blue 最深用白色，其余黑色
    value_labels = []
    for i, (noise, txt_color) in enumerate(zip(uniq_noise, text_colors)):
        vals = [heatmap[r_i, i] for r_i in range(len(uniq_ranks))]
        bars = ax.bar(x + i * slot, vals, bar_width, color=colors_noise[i], edgecolor="white",
                      linewidth=0.6, label=f"$\\sigma$={noise:.2f}")
        for r_i, (bar, v) in enumerate(zip(bars, vals)):
            bx = bar.get_x() + bar.get_width() / 2
            by = v - 1.2  # 横排放在柱内顶部，向上缩进确保不截断
            value_labels.append(
                ax.text(bx, by, f"{v:.2f}", ha="center", va="top", fontsize=5.2,
                        color=txt_color)
            )
    ax.set_xticks(x + slot * 1.5)
    ax.set_xticklabels([f"r={r}" for r in uniq_ranks])
    ax.set_xlabel("Rank")
    ax.set_ylabel("Ratio (%)")
    ax.set_title("(b) Ratio by rank and noise")
    legend = ax.legend(fontsize=8, loc="upper right", ncol=2,
                       columnspacing=0.9, handletextpad=0.4)
    ax.set_ylim(0, heatmap.max() * 1.08)  # 压低上限，让柱子拉长到接近数据最大值
    ax.set_xlim(-0.7, 14.5)  # 收紧 X 范围，拉大柱心像素间距避免数字重叠

    # Fail generation if annotations actually collide at the final canvas size.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_boxes = [label.get_window_extent(renderer)
                   for label in value_labels]
    legend_box = legend.get_window_extent(renderer)
    for i, box in enumerate(label_boxes):
        if box.overlaps(legend_box):
            raise RuntimeError(f"Panel (b) value label {i} overlaps the legend")
        for j in range(i):
            if box.overlaps(label_boxes[j]):
                raise RuntimeError(f"Panel (b) value labels {j} and {i} overlap")

    fig.suptitle("HOOI-plus-tail empirical reference-scale comparison",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = OUT / "fig_error_bound_verification.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
