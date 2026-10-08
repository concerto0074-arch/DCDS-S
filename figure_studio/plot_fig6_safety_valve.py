#!/usr/bin/env python
"""Figure 6 — fig_safety_valve_scatter.png  (§5.5 SE 安全阀激活图, 单面板)

108 窗口 SE–r_eff 论证性散点:
- Wong (2011) 色盲友好调色板 (蓝/橙/蓝绿)
- τ / r_large 阈值线 + 触发区阴影 (0/108) + 四象限计数
- 确定性微抖动缓解整数 r_eff 重叠 (图注中说明)
- 无图内标题 (caption 承担描述), 白底, 网格 alpha=0.15

数据: data/fig6_safety_valve.json  (由 export_data.py 生成)
运行: python plot_fig6_safety_valve.py
输出: output/fig_safety_valve_scatter.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDIO = Path(__file__).resolve().parent
DATA = STUDIO / "data"
OUT = STUDIO / "output"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.grid": False, "axes.axisbelow": True,
    "axes.linewidth": 0.7, "axes.edgecolor": "#333333",
    "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.labelcolor": "#333333", "text.color": "#333333",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# Wong (2011) color-blind-safe palette
WONG = {"GM12878": "#0072B2", "K562": "#E69F00", "IMR90": "#009E73"}
MARKERS = {"GM12878": "o", "K562": "s", "IMR90": "D"}
VERM = "#D55E00"          # Wong vermillion (trigger zone)
VERM_TXT = "#A64B00"      # darker vermillion for text


def main():
    d = json.loads((DATA / "fig6_safety_valve.json").read_text(encoding="utf-8"))
    TAU = float(d["tau"])
    R_LARGE = float(d["r_large"])

    recs = []
    for name, regions in d["cell_lines"].items():
        for r in regions:
            r["cell_line"] = name
            recs.append(r)
    n_all = len(recs)

    # quadrant census
    n_ur = sum(1 for r in recs if r["probe_entropy"] > TAU and r["r_eff"] >= R_LARGE)
    n_ll = sum(1 for r in recs if r["probe_entropy"] <= TAU and r["r_eff"] < R_LARGE)
    n_ul = sum(1 for r in recs if r["probe_entropy"] <= TAU and r["r_eff"] >= R_LARGE)
    n_tr = n_all - n_ur - n_ll - n_ul
    print(f"quadrant census: highSE-highRank={n_ur} lowSE-lowRank={n_ll} "
          f"lowSE-highRank={n_ul} trigger={n_tr}")

    rng = np.random.default_rng(7)

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    X_MAX = 6.6
    ax.set_xlim(-0.35, X_MAX)
    ax.set_ylim(0, 26)

    # trigger zone shading + threshold lines
    ax.fill_between([TAU, X_MAX], 0, R_LARGE, color=VERM, alpha=0.05, zorder=0)
    ax.axvline(TAU, color="#666666", ls="--", lw=0.9, alpha=0.9, zorder=1)
    ax.axhline(R_LARGE, color=VERM, ls="--", lw=0.9, alpha=0.9, zorder=1)
    ax.text(TAU, 25.7, fr"$\tau = {TAU:g}$", ha="center", va="bottom",
            fontsize=8.5, color="#555555")
    ax.text(X_MAX - 0.05, R_LARGE + 0.3, fr"$r_{{\mathrm{{large}}}} = {R_LARGE:g}$",
            ha="right", va="bottom", fontsize=8.5, color=VERM_TXT)

    # scatter per cell line (deterministic jitter for visibility)
    for name in ["GM12878", "K562", "IMR90"]:
        sub = [r for r in recs if r["cell_line"] == name and not r.get("disagreement")]
        x = np.array([r["probe_entropy"] for r in sub]) + rng.uniform(-0.07, 0.07, len(sub))
        y = np.array([r["r_eff"] for r in sub], float) + rng.uniform(-0.4, 0.4, len(sub))
        ax.scatter(x, y, marker=MARKERS[name], s=34, color=WONG[name],
                   edgecolors="white", linewidths=0.6, alpha=0.88, zorder=3, label=name)

    dis = [r for r in recs if r.get("disagreement")]
    if dis:
        x = np.array([r["probe_entropy"] for r in dis])
        y = np.array([r["r_eff"] for r in dis], float)
        ax.scatter(x, y, marker="X", s=70, facecolors="none", edgecolors=VERM,
                   linewidths=1.2, zorder=4, label="triggered")

    # trigger-zone annotation — empty zone means the two criteria agree everywhere
    ax.text(5.55, 9.8, "trigger zone (empty)\n"
            fr"$SE>\tau$ and $r_{{\mathrm{{eff}}}}<r_{{\mathrm{{large}}}}$"
            f"\n{n_tr} / {n_all} windows\n"
            r"$\Rightarrow$ criteria agree",
            ha="center", va="center", fontsize=8, fontstyle="italic",
            color=VERM_TXT, alpha=0.95)

    # quadrant census box (fills the empty mid-left area)
    ax.text(0.30, 19.3,
            "quadrant census\n"
            f"high SE, high rank: {n_ur}\n"
            f"low SE, low rank: {n_ll}\n"
            f"low SE, high rank: {n_ul}\n"
            f"high SE, low rank: {n_tr}",
            fontsize=7.5, va="top", color="#555555",
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#cccccc",
                      lw=0.6, alpha=0.9))

    ax.set_xlabel(r"Structural entropy $SE_2$ of low-rank background")
    ax.set_ylabel(r"Effective rank $r_{\mathrm{eff}}$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.0, 1.02),
              handletextpad=0.4, columnspacing=1.2)

    fig.tight_layout()
    out = OUT / "fig_safety_valve_scatter.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
