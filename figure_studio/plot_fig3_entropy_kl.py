#!/usr/bin/env python
"""Figure 3 — fig_entropy_kl_diagnosis.png  (§5.2-5.3 SE-KL 诊断, 2×2)

(a) 34 窗口 SE 排序分布 (2 低 SE vs 32 高 SE, τ=5.0 标出)
(b) SE vs 重构拟合散点 (Pearson r=-0.857)
(c) SE vs KL-prox θ 散点 (Pearson r=0.959)
(d) KL-prox θ vs 下游 F1 (5 个 ground-truth 窗口, r=0.987)

数据: data/fig3_entropy_kl.json  (由 export_data.py 生成)
运行: python plot_fig3_entropy_kl.py
输出: output/fig_entropy_kl_diagnosis.png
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

# ── 统一配色/标记系统 ──
C_LOW   = "#3F7EAB"   # steel blue  (low SE)
C_HIGH  = "#C06050"   # warm brick  (high SE)
C_REG   = "#78909C"   # slate gray  (regression lines)
C_TAU   = "#455A64"   # dark slate  (tau threshold)
S_BG   = 40     # background 34-window points
S_ORIG = 70     # original 5 windows (diamond)
S_D    = 100    # panel (d) F1 points
LW_REG = 1.3
FS_TITLE = 11
FS_LABEL = 10
FS_STATS = 8

ORIG5_LABELS = {
    "chr1 150-155Mb", "chr2 90-95Mb", "chr17 40-45Mb",
    "chr21 33.5-38.5Mb", "chr22 20-25Mb",
}
# panel (d) per-point label placement
D_LAB_POS = {
    "chr1":  ((0, 9),   "center", "bottom"),
    "chr2":  ((7, 5),   "left",   "bottom"),
    "chr17": ((8, -4),  "left",   "top"),
    "chr21": ((-8, 3),  "right",  "bottom"),
    "chr22": ((-8, -4), "right",  "top"),
}


def main():
    d = json.loads((DATA / "fig3_entropy_kl.json").read_text(encoding="utf-8"))
    wins = d["windows"]
    TAU_SE = d["tau"]
    wins_sorted = sorted(wins, key=lambda w: w["se_rank20"])

    def _is_orig(w):
        return w["label"] in ORIG5_LABELS

    _stats_kw = dict(boxstyle="round,pad=0.35", facecolor="white",
                     edgecolor="#D3D3D3", alpha=0.92)

    fig = plt.figure(figsize=(12.5, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.30)

    # ── (a) SE distribution — sorted lollipop ──
    ax = fig.add_subplot(gs[0, 0])
    n = len(wins_sorted)
    xs_pos = np.arange(n)
    se_vals = [w["se_rank20"] for w in wins_sorted]
    bar_c = [C_LOW if s <= TAU_SE else C_HIGH for s in se_vals]
    ax.vlines(xs_pos, 0, se_vals, colors=bar_c, linewidth=1.4, alpha=0.85)
    ax.scatter(xs_pos, se_vals, s=22, c=bar_c, edgecolors="white",
               linewidth=0.3, zorder=5)
    # de-cluttered rank axis (34 rotated labels removed); name only low-SE outliers
    n_low = sum(1 for s in se_vals if s <= TAU_SE)
    tick_pos = [0, 9, 19, 29] if n >= 30 else list(xs_pos)
    tick_pos = [t for t in tick_pos if t < n]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([str(t + 1) for t in tick_pos], fontsize=8)
    for xp, w, s in zip(xs_pos, wins_sorted, se_vals):
        if s <= TAU_SE:
            ax.annotate(w["label"].replace("Mb", "").strip(), (xp, s),
                        xytext=(-2, 12), textcoords="offset points",
                        fontsize=7.5, color=C_LOW, rotation=90,
                        ha="center", va="bottom", fontweight="semibold")
    ax.axhline(y=TAU_SE, color=C_TAU, linestyle="--", lw=1.1, alpha=0.65)
    ax.text(n - 0.5, TAU_SE + 0.12, fr"$\tau = {TAU_SE}$", ha="right",
            va="bottom", fontsize=FS_STATS + 1, color=C_TAU)
    ax.set_xlim(-1.5, n + 0.5)
    ax.set_ylim(-0.2, max(se_vals) + 0.9)
    ax.set_xlabel("Genomic windows sorted by SE (n = %d)" % n, fontsize=FS_LABEL)
    ax.set_ylabel("Structural Entropy (rank=20)", fontsize=FS_LABEL)
    ax.set_title("(a) SE Distribution", fontsize=FS_TITLE, fontweight="semibold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.18, linewidth=0.4, color="#D3D3D3")

    # ── (b) SE vs Fit scatter ──
    ax = fig.add_subplot(gs[0, 1])
    se_arr = np.array([w["se_rank20"] for w in wins])
    fi_arr = np.array([w["fit_rank20"] for w in wins])
    for w in wins:
        c = C_LOW if w["se_rank20"] <= TAU_SE else C_HIGH
        if _is_orig(w):
            ax.scatter(w["se_rank20"], w["fit_rank20"], s=S_ORIG,
                       color=c, marker="D", edgecolors="black",
                       linewidth=0.8, zorder=5)
        else:
            ax.scatter(w["se_rank20"], w["fit_rank20"], s=S_BG,
                       color=c, edgecolors="white", linewidth=0.3,
                       zorder=3, alpha=0.70)
    z = np.polyfit(se_arr, fi_arr, 1)
    p_line = np.poly1d(z)
    xr = np.linspace(se_arr.min() - 0.2, se_arr.max() + 0.2, 80)
    ax.plot(xr, p_line(xr), "--", color=C_REG, lw=LW_REG, alpha=0.65)
    ax.axvline(x=TAU_SE, color=C_TAU, linestyle=":", lw=0.9, alpha=0.45)
    r_fit = d["correlations"]["se_vs_fit"]["pearson_r"]
    ax.text(0.97, 0.95, f"$r = {r_fit:.3f}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=FS_STATS + 1, fontweight="bold",
            bbox=_stats_kw)
    ax.set_xlabel("Structural Entropy (rank=20)", fontsize=FS_LABEL)
    ax.set_ylabel("Reconstruction Fit (%)", fontsize=FS_LABEL)
    ax.set_title("(b) SE vs. Fit", fontsize=FS_TITLE, fontweight="semibold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.12, linewidth=0.4, color="#D3D3D3")

    # ── (c) SE vs KL-prox θ scatter ──
    ax = fig.add_subplot(gs[1, 0])
    valid = [w for w in wins if w["kl_prox_theta"] is not None]
    se_v = np.array([w["se_rank20"] for w in valid])
    th_v = np.array([w["kl_prox_theta"] for w in valid])
    for w in valid:
        c = C_LOW if w["se_rank20"] <= TAU_SE else C_HIGH
        if _is_orig(w):
            ax.scatter(w["se_rank20"], w["kl_prox_theta"], s=S_ORIG,
                       color=c, marker="D", edgecolors="black",
                       linewidth=0.8, zorder=5)
        else:
            ax.scatter(w["se_rank20"], w["kl_prox_theta"], s=S_BG,
                       color=c, edgecolors="white", linewidth=0.3,
                       zorder=3, alpha=0.70)
    z = np.polyfit(se_v, th_v, 1)
    p_line = np.poly1d(z)
    xr = np.linspace(se_v.min() - 0.2, se_v.max() + 0.2, 80)
    ax.plot(xr, p_line(xr), "--", color=C_REG, lw=LW_REG, alpha=0.65)
    ax.axvline(x=TAU_SE, color=C_TAU, linestyle=":", lw=0.9, alpha=0.45)
    r_kl = d["correlations"]["se_vs_kl_prox_theta"]["pearson_r"]
    p_kl = d["correlations"]["se_vs_kl_prox_theta"]["pearson_p"]
    ax.text(0.97, 0.05, f"$r = {r_kl:.3f}$, $p = {p_kl:.1e}$",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FS_STATS + 1, fontweight="bold", bbox=_stats_kw)
    ax.set_xlabel("Structural Entropy (rank=20)", fontsize=FS_LABEL)
    ax.set_ylabel(r"KL-prox $\theta$", fontsize=FS_LABEL)
    ax.set_title("(c) SE vs. KL-prox Exponent", fontsize=FS_TITLE, fontweight="semibold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.12, linewidth=0.4, color="#D3D3D3")

    # ── (d) KL-prox θ vs F1 — original 5 windows ──
    ax = fig.add_subplot(gs[1, 1])
    gm_f1 = d["orig5_f1"]
    w_theta = {w["label"]: w["kl_prox_theta"] for w in wins if w["kl_prox_theta"] is not None}
    w_se = {w["label"]: w["se_rank20"] for w in wins}
    d_x, d_y = [], []
    for lbl, chrom in d["orig5_map"].items():
        theta = w_theta.get(lbl)
        f1 = gm_f1.get(chrom)
        if theta is not None and f1 is not None:
            d_x.append(theta)
            d_y.append(f1)
            c = C_LOW if w_se.get(lbl, 99) <= TAU_SE else C_HIGH
            ax.scatter(theta, f1, s=S_D, marker="D", color=c,
                       edgecolors="black", linewidth=0.8, zorder=6)
            xytext, ha, va = D_LAB_POS.get(chrom, ((7, 5), "left", "bottom"))
            ax.annotate(chrom, (theta, f1), fontsize=7.5, color="#444444",
                        ha=ha, va=va, xytext=xytext, textcoords="offset points",
                        zorder=7)
    if len(d_x) >= 3:
        z = np.polyfit(d_x, d_y, 1)
        p_line = np.poly1d(z)
        xr = np.linspace(min(d_x) - 0.02, max(d_x) + 0.02, 60)
        ax.plot(xr, p_line(xr), "--", color=C_REG, lw=LW_REG, alpha=0.6)
        r_f1 = np.corrcoef(d_x, d_y)[0, 1]
        ax.text(0.97, 0.05, f"$r = {r_f1:.3f}$",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS_STATS + 1, fontweight="bold", bbox=_stats_kw)
    ax.set_xlabel(r"KL-prox $\theta$", fontsize=FS_LABEL)
    ax.set_ylabel("In-Range F1", fontsize=FS_LABEL)
    ax.set_title("(d) KL Exponent vs. F1", fontsize=FS_TITLE, fontweight="semibold")
    ax.set_ylim(-0.04, 0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.12, linewidth=0.4, color="#D3D3D3")

    # ── 底部共享图例 ──
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_LOW,
               markersize=6, label=fr"low-SE ($SE \leq \tau$): {n_low}"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_HIGH,
               markersize=6, label=fr"high-SE ($SE > \tau$): {n - n_low}"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white",
               markeredgecolor="black", markersize=7, markeredgewidth=0.9,
               label="Original 5 windows"),
        Line2D([0], [0], color=C_REG, linestyle="--", lw=LW_REG,
               label="Linear fit"),
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=4, fontsize=9, columnspacing=1.4,
               handlelength=1.6, borderpad=0.4, frameon=False,
               bbox_to_anchor=(0.5, 0.01))

    out = OUT / "fig_entropy_kl_diagnosis.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
