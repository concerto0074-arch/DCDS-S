#!/usr/bin/env python
"""Figure 7 — fig_reff_radar_overview.png  (§5.5 跨细胞系一致性, 1×2)

(a) 三细胞系 r_eff 分组柱状 (5 区域, r=10/r=20 参考线)
(b) 5 轴极坐标雷达 (SE-fit |r|, SE-RelErr |r|, -log10 p, Fit retention, Rank reduction)
    底部单排 5 项 legend

数据: data/fig7_cross_cellline.json  (由 export_data.py 生成)
运行: python plot_fig7_reff_radar.py
输出: output/fig_reff_radar_overview.png
"""
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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

PALETTE = {"GM12878": "#3F7EAB", "K562": "#E8A838", "IMR90": "#2A9D8F"}
BAR_EDGES = {"GM12878": "#2F5D80", "K562": "#A8791F", "IMR90": "#1E6E62"}
MARKERS = {"GM12878": "o", "K562": "s", "IMR90": "D"}
LINESTYLES = {"GM12878": "-", "K562": "--", "IMR90": "-."}
LINEWIDTHS = {"GM12878": 2.8, "K562": 2.2, "IMR90": 2.2}

RADAR_AXES = [
    ("SE-fit $|r|$", "se_fit_r_abs", 0.80, 0.95),
    ("SE-RelErr $|r|$", "se_err_r_abs", 0.80, 0.95),
    (r"$-\log_{10} p$", "neg_log10_p", 0.0, 12.0),
    ("Fit retention\n(%)", "fit_retention_pct", 80.0, 100.0),
    ("Rank reduction\n(%)", "rank_reduction_pct", 0.0, 40.0),
]


def main():
    d = json.loads((DATA / "fig7_cross_cellline.json").read_text(encoding="utf-8"))
    region_labels = d["region_labels"]
    cell_data = d["cell_lines"]
    cell_names = list(cell_data.keys())

    fig = plt.figure(figsize=(13.2, 6.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.1], wspace=0.28,
                          left=0.06, right=0.985, top=0.90, bottom=0.135)

    # ── (a) r_eff distribution — soft-fill bars with deep edges ──
    ax_left = fig.add_subplot(gs[0, 0])
    n_cells = len(cell_names)
    bar_width = 0.24
    x_positions = np.arange(len(region_labels))
    for ci, cname in enumerate(cell_names):
        r_effs = cell_data[cname].get("r_eff_per_region", [])
        if not r_effs:
            continue
        offset = (ci - n_cells / 2 + 0.5) * bar_width
        bars = ax_left.bar(x_positions + offset, r_effs, bar_width,
                           color=PALETTE[cname],
                           edgecolor=BAR_EDGES[cname], linewidth=1.1,
                           zorder=3)
        for bar, rv in zip(bars, r_effs):
            ax_left.text(bar.get_x() + bar.get_width() / 2,
                         bar.get_height() + 0.35, str(rv),
                         ha="center", va="bottom", fontsize=8,
                         color="#555555")
    ax_left.axhline(y=10, color="#3F7EAB", linestyle="--", lw=1.0, alpha=0.40)
    ax_left.axhline(y=20, color="#E8A838", linestyle="--", lw=1.0, alpha=0.40)
    ax_left.set_xticks(x_positions)
    ax_left.set_xticklabels(region_labels, fontsize=10.5)
    ax_left.set_ylabel(r"$r_{\mathrm{eff}}$", fontsize=11)
    ax_left.set_ylim(0, 27)
    ax_left.set_title(r"(a) Consistent $r_{\mathrm{eff}}$ across cell lines",
                      fontsize=11.5, fontweight="bold", pad=10)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.grid(linewidth=0.5, linestyle="--", axis="y",
                 color="#D3D3D3", alpha=0.7)
    ax_left.set_axisbelow(True)

    # ── (b) Radar chart — tightened ranges, polygons in mid-outer ring ──
    ax_right = fig.add_subplot(gs[0, 1], polar=True)
    labels = [a[0] for a in RADAR_AXES]
    n = len(RADAR_AXES)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    ax_right.set_theta_offset(np.pi / 2)
    ax_right.set_theta_direction(-1)
    ax_right.set_xticks(angles[:-1])
    ax_right.set_xticklabels(labels, fontsize=10.5)
    ax_right.tick_params(axis="x", pad=16)
    ax_right.set_ylim(0, 1.0)
    ax_right.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_right.set_yticklabels(["25%", "50%", "75%", "100%"],
                             fontsize=8, color="#999999")
    ax_right.set_rlabel_position(18)
    ax_right.grid(True, color="#D3D3D3", alpha=0.6, linewidth=0.5,
                  linestyle="--")
    ax_right.spines["polar"].set_color("#D3D3D3")
    ax_right.spines["polar"].set_linewidth(0.5)

    for name in cell_names:
        m = cell_data[name]
        vals = []
        for _, key, vmin, vmax in RADAR_AXES:
            raw = m[key]
            v = (raw - vmin) / (vmax - vmin)
            v = max(0.0, min(1.0, v))
            vals.append(v)
        vals += vals[:1]
        color = PALETTE[name]
        ax_right.plot(angles, vals, color=color, lw=LINEWIDTHS[name],
                      linestyle=LINESTYLES[name],
                      marker=MARKERS[name], markersize=8,
                      markeredgecolor="white", markeredgewidth=0.9,
                      zorder=3)
        ax_right.fill(angles, vals, color=PALETTE[name],
                      alpha=0.20, zorder=1)

    ax_right.set_title("(b) Core metrics agree across cell lines",
                       fontsize=11.5, fontweight="bold", pad=14)

    # ── ONE single-row legend strip at figure bottom ──
    legend_handles = [
        Line2D([0], [0], color="#3F7EAB", lw=1.0, ls="--", alpha=0.6,
               label="$r=10$ ref."),
        Line2D([0], [0], color="#E8A838", lw=1.0, ls="--", alpha=0.6,
               label="$r=20$ ref."),
    ]
    for cname in cell_names:
        legend_handles.append(
            Line2D([0], [0], color=PALETTE[cname], lw=LINEWIDTHS[cname],
                   linestyle=LINESTYLES[cname],
                   marker=MARKERS[cname], markersize=7,
                   markeredgecolor="white", markeredgewidth=0.8,
                   label=cname))
    fig.legend(handles=legend_handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.02), ncol=5, frameon=False,
               fontsize=10, columnspacing=2.2, handlelength=2.6)

    out = OUT / "fig_reff_radar_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
