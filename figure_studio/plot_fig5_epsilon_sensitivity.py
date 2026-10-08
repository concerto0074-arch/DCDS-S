#!/usr/bin/env python
"""Figure 5 — fig_epsilon_sensitivity.png  (§5.4 ε 敏感性分析, 1×2)

(a) 三细胞系 rank_reduction_pct vs ε
(b) 三细胞系 fit_retention_pct vs ε
    默认 ε=0.1 处标注竖虚线

数据: data/fig5_epsilon_sensitivity.json  (由 export_data.py 生成)
运行: python plot_fig5_epsilon_sensitivity.py
输出: output/fig_epsilon_sensitivity.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

# 细胞系配色 (与 fig4 一致)
CL_COLORS = {"GM12878": "#3F7EAB", "K562": "#E8A838", "IMR90": "#2A9D8F"}
CL_MARKERS = {"GM12878": "o", "K562": "s", "IMR90": "^"}


def main():
    d = json.loads((DATA / "fig5_epsilon_sensitivity.json").read_text(encoding="utf-8"))
    EPSILON = d["epsilon"]
    cell_lines = d["cell_lines"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)

    for cname, s in cell_lines.items():
        sweep = s.get("epsilon_sweep", [])
        if not sweep:
            continue
        eps_list = [e["epsilon"] for e in sweep]
        rank_red = [e["rank_reduction_pct"] for e in sweep]
        relative_fit = [e["fit_retention_pct"] for e in sweep]
        color = CL_COLORS.get(cname, "#333333")
        mk = CL_MARKERS.get(cname, "o")

        axL.plot(eps_list, rank_red, marker=mk, color=color, lw=1.8, ms=6,
                 markerfacecolor="white", markeredgewidth=1.1, markeredgecolor=color,
                 label=cname)
        axR.plot(eps_list, relative_fit, marker=mk, color=color, lw=1.8, ms=6,
                 markerfacecolor="white", markeredgewidth=1.1, markeredgecolor=color,
                 label=cname)

    for ax in (axL, axR):
        ax.axvline(x=EPSILON, color="#333333", linestyle=":", lw=1.0, alpha=0.5)
        ax.set_xlabel(r"Spectral energy tolerance $\epsilon$")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linewidth=0.5, linestyle="--")

    axL.set_ylabel("Rank reduction (%)")
    axL.set_title(r"(a) Rank reduction vs. $\epsilon$", fontweight="bold")
    axR.axhline(100, color="#777777", linestyle="--", lw=0.9, alpha=0.7)
    axR.text(0.198, 100.25, "fixed $r=25$ reference", ha="right", va="bottom",
             fontsize=7.5, color="#666666")
    axR.set_ylabel("Relative mean fit (%)")
    axR.set_title(r"(b) Mean fit relative to fixed $r=25$", fontweight="bold")

    axL.annotate(f"Default $\\epsilon={EPSILON}$", (EPSILON, axL.get_ylim()[1]),
                 fontsize=8, ha="left", va="top", xytext=(4, -4),
                 textcoords="offset points", color="#333333")
    axL.legend(frameon=False, fontsize=9, loc="upper left")
    axR.legend(frameon=False, fontsize=9, loc="lower left")

    out = OUT / "fig_epsilon_sensitivity.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
