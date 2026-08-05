#!/usr/bin/env python
"""Figure 6 — fig_safety_valve_scatter.png  (§5.4 SE 安全阀激活图, 单面板)

108 窗口的 SE–r_eff 散点: disagreement 点用红色 X 标记,
其余按细胞系配色; τ=5.0 / r_large=20 阈值线 + safety-valve 区域阴影。

数据: data/fig6_safety_valve.json  (由 export_data.py 生成)
运行: python plot_fig6_safety_valve.py
输出: output/fig_safety_valve_scatter.png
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

PALETTE = {"GM12878": "#3F7EAB", "K562": "#E8A838", "IMR90": "#2A9D8F"}
MARKERS = {"GM12878": "o", "K562": "s", "IMR90": "D"}


def main():
    d = json.loads((DATA / "fig6_safety_valve.json").read_text(encoding="utf-8"))
    TAU = d["tau"]
    R_LARGE = d["r_large"]

    all_regions = []
    for name, regions in d["cell_lines"].items():
        for r in regions:
            r["cell_line"] = name
            all_regions.append(r)

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    X_MAX = 7.3
    ax.set_xlim(-0.3, X_MAX)
    ax.set_ylim(0, 26)

    # Safety-valve TRIGGER zone = SE > tau AND r_eff < r_large (lower-right box).
    # Points with r_eff > r_large sit ABOVE this box and are NOT triggered.
    ax.fill_between([TAU, X_MAX], 0, R_LARGE, color="#C06060", alpha=0.08, zorder=0)
    ax.axhline(y=R_LARGE, color="#C06060", linestyle="--", lw=1.0, alpha=0.55)
    ax.axvline(x=TAU, color="#333333", linestyle="--", lw=1.0, alpha=0.5)
    ax.text(X_MAX - 0.1, R_LARGE + 0.35, fr"$r_{{\mathrm{{large}}}} = {int(R_LARGE)}$",
            ha="right", va="bottom", fontsize=8, color="#B04A45")

    plotted_labels = set()
    for r in all_regions:
        se = r["probe_entropy"]
        r_eff = r["r_eff"]
        is_disagree = r.get("disagreement", False)
        cl = r["cell_line"]
        if is_disagree:
            color = "#C06060"
            marker = "X"
            size = 80
            alpha = 0.9
        else:
            color = PALETTE.get(cl, "#888")
            marker = MARKERS.get(cl, "o")
            size = 40
            alpha = 0.7
        label = cl if cl not in plotted_labels and not is_disagree else None
        if label:
            plotted_labels.add(cl)
        ax.scatter(se, r_eff, marker=marker, s=size, color=color, edgecolors="black",
                   linewidth=0.3, zorder=3, alpha=alpha, label=label)

    ax.annotate(f"Safety-valve trigger zone\n"
                fr"$SE>\tau$ and $r_{{\mathrm{{eff}}}}<r_{{\mathrm{{large}}}}$"
                f"\n(0 / {len(all_regions)} windows entered)",
                xy=(6.15, 9.5), fontsize=8, ha="center", va="center",
                color="#B04A45", fontstyle="italic", alpha=0.9)
    ax.set_xlabel(r"Structural entropy $SE_2$ of low-rank background", fontsize=11)
    ax.set_ylabel(r"Effective rank $r_{\mathrm{eff}}$", fontsize=11)
    ax.set_title(f"SE–$r_{{\\mathrm{{eff}}}}$ safety-valve activation map ({len(all_regions)} windows)",
                 fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.5, linestyle="--")
    ax.legend(frameon=False, fontsize=9, loc="lower right", title="Cell line", title_fontsize=9)

    fig.tight_layout()
    out = OUT / "fig_safety_valve_scatter.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
