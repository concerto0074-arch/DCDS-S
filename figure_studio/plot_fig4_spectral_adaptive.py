#!/usr/bin/env python
"""Spectral rank selection and tolerance sensitivity (2x2).

(a) GM12878 five-window probe spectra
(b) cumulative observed spectral energy and selected rank
(c) rank reduction versus epsilon
(d) relative mean fit versus epsilon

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
CL_MARKERS = {"GM12878": "o", "K562": "s", "IMR90": "^"}


def main():
    d = json.loads((DATA / "fig4_spectral_adaptive.json").read_text(encoding="utf-8"))
    sensitivity = json.loads(
        (DATA / "fig5_epsilon_sensitivity.json").read_text(encoding="utf-8")
    )
    EPSILON = d["epsilon"]
    R_SMALL, R_LARGE = d["r_small"], d["r_large"]
    all_summaries = d["cell_lines"]
    gm = all_summaries.get("GM12878")
    cell_names = list(all_summaries.keys())

    grid_kw = dict(alpha=0.5, linewidth=0.5, linestyle="--", color="#D3D3D3")
    fig = plt.figure(figsize=(13.5, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.28,
                          left=0.07, right=0.98, top=0.955, bottom=0.16)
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
            ax_a.scatter(r_eff, sv[r_eff - 1], s=38, marker="D", color=color,
                         edgecolor="white", linewidth=0.8, zorder=5)
    ax_a.set_xlabel("Singular value index $i$")
    ax_a.set_ylabel(r"Singular value $\sigma_i$")
    ax_a.set_title("(a) Spectral decay from the randomized probe ($L=30$)", fontweight="bold")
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
        r_eff = r["r_eff_default"]
        ax_b.scatter(r_eff, cumratio[r_eff - 1], s=38, marker="D", color=color,
                     edgecolor="white", linewidth=0.8, zorder=5)
    ax_b.axhline(y=1 - EPSILON, color="#555555", linestyle="--", lw=1.2, alpha=0.6)
    ax_b.set_xlabel("Rank $r$")
    ax_b.set_ylabel("Cumulative spectral energy ratio")
    ax_b.set_title("(b) Effective rank from spectral energy retention", fontweight="bold")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(**grid_kw)
    ax_b.set_axisbelow(True)

    # (c,d) Epsilon sensitivity across cell lines
    for name, s in sensitivity["cell_lines"].items():
        sweep = s.get("epsilon_sweep", [])
        eps = [row["epsilon"] for row in sweep]
        rank_reduction = [row["rank_reduction_pct"] for row in sweep]
        relative_fit = [row["fit_retention_pct"] for row in sweep]
        color = CL_COLORS.get(name, "#555555")
        marker = CL_MARKERS.get(name, "o")
        common = dict(marker=marker, color=color, lw=1.7, ms=5.5,
                      markerfacecolor="white", markeredgecolor=color,
                      markeredgewidth=1.0, label=name)
        ax_c.plot(eps, rank_reduction, **common)
        ax_d.plot(eps, relative_fit, **common)
    for ax in (ax_c, ax_d):
        ax.axvline(EPSILON, color="#555555", ls=":", lw=1.0)
        ax.set_xlabel(r"Spectral energy tolerance $\epsilon$")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(**grid_kw)
    ax_c.set_ylabel("Rank reduction (%)")
    ax_c.set_title(r"(c) Rank reduction versus $\epsilon$", fontweight="bold")
    ax_d.axhline(100, color="#777777", ls="--", lw=0.9)
    ax_d.set_ylabel("Relative mean fit (%)")
    ax_d.set_title(r"(d) Fit versus $\epsilon$", fontweight="bold")

    # Consolidated bottom shared legends (no in-panel legends): panels (a,b)
    # encode genomic windows, panels (c,d) encode cell lines. Two centred rows
    # keep the two unrelated encodings separate yet uncluttered.
    region_handles = [
        Line2D([0], [0], color=c, lw=1.6, marker="o", ms=4,
               markerfacecolor="white", markeredgecolor=c, markeredgewidth=0.9,
               label=lbl)
        for lbl, c in REGION_COLORS.items()
    ]
    ab_marker_handles = [
        Line2D([0], [0], color="#555555", lw=1.2, ls="--",
               label=f"Energy target $1-\\epsilon={1 - EPSILON:.1f}$"),
        Line2D([0], [0], color="#555555", marker="D", lw=0, ms=5,
               markeredgecolor="white", label="Selected rank"),
    ]
    cell_handles = [
        Line2D([0], [0], marker=CL_MARKERS[n], color=CL_COLORS[n], lw=1.7, ms=6,
               markerfacecolor="white", markeredgecolor=CL_COLORS[n],
               markeredgewidth=1.0, label=n)
        for n in cell_names
    ]
    leg_ab = fig.legend(
        handles=region_handles + ab_marker_handles, loc="lower center",
        bbox_to_anchor=(0.5, 0.052), frameon=False, ncol=7,
        title="Panels (a,b): genomic window (GM12878)", title_fontsize=9,
        columnspacing=1.3, handletextpad=0.5, labelspacing=0.40)
    fig.add_artist(leg_ab)
    leg_cd = fig.legend(
        handles=cell_handles, loc="lower center",
        bbox_to_anchor=(0.5, 0.006), frameon=False, ncol=3,
        title="Panels (c,d): cell line", title_fontsize=9,
        columnspacing=1.6, handletextpad=0.5, labelspacing=0.40)
    fig.add_artist(leg_cd)

    out = OUT / "fig_spectral_adaptive_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
