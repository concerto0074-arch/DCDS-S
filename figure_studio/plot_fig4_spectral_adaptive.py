#!/usr/bin/env python
"""Figure 4 — fig_spectral_adaptive_overview.png  (§5.4 谱自适应总览, 2×2)

(a) GM12878 五窗口试探背景谱衰减 (r0=5)
(b) 谱能量保留 → 有效秩 r_eff
(c) 三细胞系 SE–r_eff 交叉验证散点
(d) 二档 vs 连续自适应 Pareto 对比 (含固定秩 r=10/20/25 参考)

数据: data/fig4_spectral_adaptive.json  (由 export_data.py 生成)
运行: python plot_fig4_spectral_adaptive.py
输出: output/fig_spectral_adaptive_overview.png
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

# 区域配色 (Tol muted, 与细胞系三色区分)
REGION_COLORS = {
    "chr1 150-155Mb": "#CC6677",       # rose
    "chr2 90-95Mb": "#332288",         # indigo
    "chr17 40-45Mb": "#8C564B",        # brown
    "chr21 33.5-38.5Mb": "#882255",    # wine
    "chr22 20-25Mb": "#999933",        # olive
}
CL_COLORS = {"GM12878": "#3F7EAB", "K562": "#E8A838", "IMR90": "#2A9D8F"}


def main():
    d = json.loads((DATA / "fig4_spectral_adaptive.json").read_text(encoding="utf-8"))
    EPSILON = d["epsilon"]
    R_SMALL, R_LARGE = d["r_small"], d["r_large"]
    all_summaries = d["cell_lines"]
    gm = all_summaries.get("GM12878")
    cell_names = list(all_summaries.keys())

    grid_kw = dict(alpha=0.5, linewidth=0.5, linestyle="--", color="#D3D3D3")
    fig = plt.figure(figsize=(13.5, 10.0))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.28,
                          left=0.07, right=0.98, top=0.955, bottom=0.135)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # (a) Spectral decay
    for r in gm["region_level"]:
        sv = np.array(r["probe_singular_values"])
        color = REGION_COLORS.get(r["label"], "#333333")
        ax_a.semilogy(range(1, len(sv) + 1), sv, marker="o", ms=3.5, lw=1.6,
                      color=color, markerfacecolor="white", markeredgewidth=0.9,
                      markeredgecolor=color)
        r_eff = r["r_eff_default"]
        if r_eff <= len(sv):
            ax_a.axvline(x=r_eff, color=color, linestyle=":", lw=0.8, alpha=0.6)
    ax_a.set_xlabel("Singular value index $i$")
    ax_a.set_ylabel(r"Singular value $\sigma_i$")
    ax_a.set_title("(a) Spectral decay of trial backgrounds ($r_0=5$)", fontweight="bold")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(**grid_kw)
    ax_a.set_axisbelow(True)

    # (b) Cumulative energy
    for r in gm["region_level"]:
        sv = np.array(r["probe_singular_values"])
        energy = sv ** 2
        total = energy.sum()
        if total < 1e-15:
            continue
        cumratio = np.cumsum(energy) / total
        color = REGION_COLORS.get(r["label"], "#333333")
        ax_b.plot(range(1, len(cumratio) + 1), cumratio, marker="o", ms=3.5, lw=1.6,
                  color=color, markerfacecolor="white", markeredgewidth=0.9,
                  markeredgecolor=color)
        ax_b.axvline(x=r["r_eff_default"], color=color, linestyle=":", lw=1.0, alpha=0.7)
    ax_b.axhline(y=1 - EPSILON, color="#555555", linestyle="--", lw=1.2, alpha=0.6)
    ax_b.set_xlabel("Rank $r$")
    ax_b.set_ylabel("Cumulative spectral energy ratio")
    ax_b.set_title("(b) Effective rank from spectral energy retention", fontweight="bold")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(**grid_kw)
    ax_b.set_axisbelow(True)

    # (c) SE-r_eff cross-validation
    gm_regions = {r["label"].split()[0]: r for r in gm["region_level"]}
    for name, s in all_summaries.items():
        cl_color = CL_COLORS.get(name, "#888")
        ses, r_effs = [], []
        for r in s["region_level"]:
            se = r.get("probe_entropy")
            r_eff = r.get("r_eff_default")
            if se is not None and r_eff is not None:
                ses.append(se)
                r_effs.append(r_eff)
        ax_c.scatter(ses, r_effs, s=70, color=cl_color, edgecolors="black",
                     linewidth=0.5, zorder=3, alpha=0.85)
    ann_specs = [
        ("chr2", "chr2 ($r_{\\mathrm{eff}}=8$)", (10, -3), "left", False),
        ("chr21", "chr21", (-40, 20), "right", True),
    ]
    for key, text, xytext, ha, arrow in ann_specs:
        if key in gm_regions:
            r = gm_regions[key]
            akw = dict(fontsize=8, ha=ha, va="center", xytext=xytext,
                       textcoords="offset points", color="#444444", zorder=6,
                       bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                 ec="none", alpha=0.85))
            if arrow:
                akw["arrowprops"] = dict(arrowstyle="-", color="#9AA5AB",
                                         lw=0.8, shrinkA=1, shrinkB=3)
            ax_c.annotate(text, (r["probe_entropy"], r["r_eff_default"]), **akw)
    ax_c.axhline(y=R_SMALL, color="#B08D2E", linestyle="--", lw=1.0, alpha=0.55)
    ax_c.axhline(y=R_LARGE, color="#A84A10", linestyle="--", lw=1.0, alpha=0.55)
    trans_c = ax_c.get_yaxis_transform()
    ax_c.text(0.985, R_SMALL + 0.35, f"$r_{{small}}={R_SMALL}$", transform=trans_c,
              fontsize=8, ha="right", va="bottom", color="#8A6D1A")
    ax_c.text(0.985, R_LARGE + 0.35, f"$r_{{large}}={R_LARGE}$", transform=trans_c,
              fontsize=8, ha="right", va="bottom", color="#8A3B12")
    ax_c.set_xlabel("Structural entropy (probe $r_0=5$)")
    ax_c.set_ylabel(r"Effective rank $r_{\mathrm{eff}}$")
    ax_c.set_title(r"(c) SE-$r_{\mathrm{eff}}$ cross-validation", fontweight="bold")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(**grid_kw)
    ax_c.set_axisbelow(True)

    # (d) Binary vs Continuous Pareto
    for name, s in all_summaries.items():
        binary = s["binary_adaptive"]
        cont = s["continuous_adaptive"]
        cl_color = CL_COLORS.get(name, "#888")
        ax_d.scatter(binary["adaptive_total_rank"], binary["mean_adaptive_fit_pct"],
                     marker="v", s=90, color=cl_color, zorder=4,
                     edgecolors="black", linewidth=0.6, alpha=0.85)
        ax_d.scatter(cont["adaptive_total_rank"], cont["mean_adaptive_fit_pct"],
                     marker="*", s=150, color=cl_color, zorder=5,
                     edgecolors="black", linewidth=0.6, alpha=0.9)
    for rank, marker, xytext, ha in [
        (10, "s", (9, -2), "left"),
        (20, "D", (9, -2), "left"),
        (25, "^", (-9, -2), "right"),
    ]:
        fits = [r.get(f"fit_rank{rank}") for r in gm["region_level"]
                if r.get(f"fit_rank{rank}") is not None]
        if fits:
            mean_fit = float(np.mean(fits))
            total_r = rank * len(fits)
            ax_d.scatter(total_r, mean_fit, marker=marker, s=65, color="#999999",
                         zorder=3, edgecolors="black", linewidth=0.5)
            ax_d.annotate(f"$r={rank}$", (total_r, mean_fit), fontsize=8,
                          ha=ha, va="center", xytext=xytext,
                          textcoords="offset points", color="#555555")
    ax_d.set_xlabel("Total rank budget")
    ax_d.set_ylabel("Mean fit (%)")
    ax_d.set_title("(d) Binary vs. continuous adaptive: Pareto comparison", fontweight="bold")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(**grid_kw)
    ax_d.set_axisbelow(True)

    # ===== 底部统一图例 (Region / Cell line / Method 三组) =====
    region_handles = [
        Line2D([0], [0], color=c, lw=1.6, marker="o", ms=4,
               markerfacecolor="white", markeredgecolor=c, markeredgewidth=0.9,
               label=lbl)
        for lbl, c in REGION_COLORS.items()
    ]
    region_handles.append(
        Line2D([0], [0], color="#555555", lw=1.2, ls="--",
               label=f"$1-\\epsilon={1 - EPSILON:.1f}$"))
    cell_handles = [
        Line2D([0], [0], marker="o", color="none", ms=7,
               markerfacecolor=CL_COLORS[n], markeredgecolor="black",
               markeredgewidth=0.5, label=n)
        for n in cell_names
    ]
    method_handles = [
        Line2D([0], [0], marker="v", color="none", ms=7,
               markerfacecolor="#777777", markeredgecolor="black",
               markeredgewidth=0.5, label="Binary SE-adaptive"),
        Line2D([0], [0], marker="*", color="none", ms=11,
               markerfacecolor="#777777", markeredgecolor="black",
               markeredgewidth=0.5, label="Continuous spectral-adaptive"),
        Line2D([0], [0], marker="s", color="none", ms=6,
               markerfacecolor="#999999", markeredgecolor="black",
               markeredgewidth=0.5, label="Fixed rank"),
    ]
    leg1 = fig.legend(handles=region_handles, loc="lower left",
                      bbox_to_anchor=(0.075, 0.012), frameon=False,
                      ncol=2, title="Region", title_fontsize=9,
                      columnspacing=1.4, handletextpad=0.6, labelspacing=0.45)
    fig.add_artist(leg1)
    leg2 = fig.legend(handles=cell_handles, loc="lower left",
                      bbox_to_anchor=(0.475, 0.012), frameon=False,
                      ncol=1, title="Cell line", title_fontsize=9,
                      handletextpad=0.6, labelspacing=0.45)
    fig.add_artist(leg2)
    leg3 = fig.legend(handles=method_handles, loc="lower left",
                      bbox_to_anchor=(0.655, 0.012), frameon=False,
                      ncol=1, title="Method", title_fontsize=9,
                      handletextpad=0.6, labelspacing=0.45)
    fig.add_artist(leg3)

    out = OUT / "fig_spectral_adaptive_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
