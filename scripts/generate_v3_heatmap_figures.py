#!/usr/bin/env python
"""
generate_v3_heatmap_figures.py
=============================
为 DCDS-S v3 论文生成出版级 Hi-C 热力图 (PNG)。

核心设计理念：每张图必须直接支撑论文的一个核心论点。

图1  fig_se_comparison_heatmap.png  — 2×3 对比图（核心论证图）
     行1: chr2 90-95Mb  (低SE, Fit约91%) — 块结构清晰, 好压缩
     行2: chr21 33.5-38.5Mb (高SE, Fit约42%) — 弥散, 难压缩
     列:   Raw | Low-rank Background (r=20) | Residual
     → 直接支撑论文命题: "SE低 → 块对角 → 低秩可压缩"

数据源: 4DNFIXP4QG5B.mcool (GM12878, 10kb resolution)
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

FIGS_DIR = PROJECT_ROOT / "docs" / "DCDS-S 论文撰写" / "论文撰写v3" / "v3.7_AIMS" / "figures"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

from loopse.struct_entropy import StructEntropyConfig, StructEntropyEngine

MCOOL_PATH = PROJECT_ROOT / "data" / "raw" / "4DNFIXP4QG5B.mcool"
COOL_URI = f"{MCOOL_PATH}::resolutions/10000"

# ── 出版级样式 ───────────────────────────────────────────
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

# 标准 Hi-C 顺序色（白→红，ColorBrewer Reds 系）：接触计数为非负量，
# 采用顺序色而非发散色，符合 Hi-C 领域惯例（Juicebox/cooltools 风格），印刷与色盲安全。
HIC_CMAP = LinearSegmentedColormap.from_list("loopse_hic", [
    (0.0, "#ffffff"), (0.15, "#fff5f0"), (0.35, "#fcbba1"),
    (0.55, "#fc9272"), (0.70, "#fb6a4a"), (0.85, "#de2d26"),
    (1.00, "#a50f15"),
])

RESIDUAL_CMAP = LinearSegmentedColormap.from_list("residual", [
    (0, "#ffffcc"), (0.3, "#fed976"), (0.6, "#fd8d3c"),
    (0.85, "#e31a1c"), (1, "#800026"),
])


def load_region(chrom, start, end):
    """从 mcool 文件加载 Hi-C 接触矩阵 (与论文实验完全一致的数据源)"""
    import cooler
    c = cooler.Cooler(COOL_URI)
    mat = c.matrix(balance=False).fetch(
        f"{chrom}:{start}-{end}", f"{chrom}:{start}-{end}"
    )
    mat = np.array(mat, dtype=np.float64)
    mat = (mat + mat.T) / 2.0
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    mat = np.maximum(mat, 0)
    return mat


def randomized_low_rank_background(matrix, rank=20, oversamples=10, n_iter=2, seed=42):
    """随机化 range-finder 低秩背景 (与论文 v3 实验完全一致的方法)

    复用 v3_real_hic_struct_entropy_experiment.py 中的实现，
    确保热力图与论文表格中的 Fit/SE 数值完全对应。
    """
    n = matrix.shape[1]
    sketch_rank = min(rank + oversamples, min(matrix.shape))
    rng = np.random.RandomState(seed)
    omega = rng.normal(size=(n, sketch_rank))
    y = matrix @ omega
    for _ in range(n_iter):
        y, _ = np.linalg.qr(y, mode="reduced")
        y = matrix @ (matrix.T @ y)
    q, _ = np.linalg.qr(y, mode="reduced")
    b = q.T @ matrix
    u_hat, s, vt = np.linalg.svd(b, full_matrices=False)
    u = q @ u_hat[:, :rank]
    s = s[:rank]
    vt = vt[:rank, :]
    background = (u * s) @ vt
    background = (background + background.T) / 2.0
    background = np.maximum(background, 0.0)
    rel_error = float(np.linalg.norm(matrix - background, "fro") / (np.linalg.norm(matrix, "fro") + 1e-12))
    fit_score = float(100.0 * (1.0 - rel_error**2))
    return background, fit_score


def plot_heatmap(ax, matrix, title, start_bp, res, show_cbar=True, cmap=HIC_CMAP):
    mat = np.log1p(np.maximum(matrix, 0))
    nonzero = mat[mat > 0]
    vmax = np.percentile(nonzero, 99) if len(nonzero) > 0 else 1.0
    im = ax.imshow(mat, cmap=cmap, aspect="equal", interpolation="none", vmin=0, vmax=vmax)
    ax.set_title(title, fontweight="bold", pad=5)
    if show_cbar:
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


# ══════════════════════════════════════════════════════════
#  核心论证图: SE 低 vs 高 区域的背景建模对比 (2×3)
# ══════════════════════════════════════════════════════════
def gen_se_comparison_heatmap():
    RES = 10000  # 10 kb

    # 论文中两个代表性区域
    regions = [
        {
            "chrom": "chr2", "start": 90_000_000, "end": 95_000_000,
            "label": "chr2: 90–95 Mb",
            "fit_expected": 91.1,
            "desc": "Low SE (clear TAD blocks)",
        },
        {
            "chrom": "chr21", "start": 33_500_000, "end": 38_500_000,
            "label": "chr21: 33.5–38.5 Mb",
            "fit_expected": 42.5,
            "desc": "High SE (diffuse structure)",
        },
    ]

    print("加载 Hi-C 数据并计算低秩背景...")
    for r in regions:
        print(f"  {r['label']} ...", end=" ")
        r["raw"] = load_region(r["chrom"], r["start"], r["end"])
        r["bg"], r["fit"] = randomized_low_rank_background(r["raw"], rank=20)
        entropy_engine = StructEntropyEngine(
            StructEntropyConfig(max_levels=3, min_tad_size=5)
        )
        r["se"] = float(entropy_engine.run(r["bg"], resolution=RES)["entropy_2d"])
        r["residual"] = r["raw"] - r["bg"]
        print(f"Fit={r['fit']:.1f}%, SE={r['se']:.4f}")

    # ── 2×3 对比图 ──────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    for row, r in enumerate(regions):
        # (a/d) Raw
        col_labels = ["Raw Hi-C", "Low-rank Background (r=20)", "Residual (Raw − B)"]
        matrices = [r["raw"], r["bg"], r["residual"]]
        cmaps = [HIC_CMAP, HIC_CMAP, RESIDUAL_CMAP]

        for col, (mat, cmap, clabel) in enumerate(zip(matrices, cmaps, col_labels)):
            ax = axes[row, col]
            letter = chr(97 + row * 3 + col)
            if col == 1:
                title = f"({letter}) {clabel}\nFit={r['fit']:.1f}%, SE={r['se']:.2f}"
            elif col == 0:
                title = f"({letter}) {clabel}\n{r['label']}"
            else:
                # 残差: 标注残差能量占比
                res_energy = np.linalg.norm(r["residual"], 'fro') ** 2
                raw_energy = np.linalg.norm(r["raw"], 'fro') ** 2
                res_ratio = res_energy / raw_energy * 100 if raw_energy > 0 else 0
                title = f"({letter}) {clabel}\nResidual energy: {res_ratio:.1f}%"
            plot_heatmap(ax, mat, title, r["start"], RES, cmap=cmap)

    # 行标签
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

    out = FIGS_DIR / "fig_se_comparison_heatmap.png"
    fig.savefig(str(out), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"\n  ✓ {out.name}")
    return out


# ══════════════════════════════════════════════════════════
#  管线全景热力图: Raw → Tensor → Manifold → Fusion (1×4)
# ══════════════════════════════════════════════════════════
DATA_DIR = PROJECT_ROOT / "data" / "results" / "verification_gm12878_chr21_20260531"
REGION_START = 33_500_000
RES = 10_000

def gen_pipeline_overview():
    """管线全景: Raw → Tensor → Manifold → Fusion"""
    panels = [
        ("(a) Raw Hi-C", "matrix_raw.npy"),
        ("(b) Tensor Channel", "matrix_tensor.npy"),
        ("(c) Manifold Channel", "matrix_manifold.npy"),
        ("(d) Fused Matrix", "fusion_matrix.npy"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    im = None
    for ax, (label, fname) in zip(axes, panels):
        mat = np.load(DATA_DIR / fname)
        mat = np.maximum(np.asarray(mat, dtype=np.float64), 0)
        m = np.log1p(mat)
        nonzero = m[m > 0]
        vmax = np.percentile(nonzero, 99) if len(nonzero) > 0 else 1.0
        im = ax.imshow(m, cmap=HIC_CMAP, aspect="equal", interpolation="none",
                       vmin=0, vmax=vmax)
        ax.set_title(label, pad=6)
        n = m.shape[0]
        tp = np.linspace(0, n - 1, 4)
        tl = [f"{(REGION_START + t * RES) / 1e6:.1f}" for t in tp]
        ax.set_xticks(tp); ax.set_xticklabels(tl, fontsize=7)
        ax.set_yticks(tp); ax.set_yticklabels(tl, fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02, label="log(1 + contacts)")
    fig.suptitle("Pipeline Overview: chr21 33.5–38.5 Mb ($N$=500, 10 kb)",
                 fontsize=12, fontweight="bold")
    out = FIGS_DIR / "fig_pipeline_overview.png"
    fig.savefig(str(out), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  ✓ {out.name}")
    return out


# ══════════════════════════════════════════════════════════
#  Top-6 loop 局部证据放大热力图 (2×3)
# ══════════════════════════════════════════════════════════
def gen_local_evidence():
    """Top-6 loop 局部证据: 每个 panel 展示 loop 锦点周围的 Hi-C 接触矩阵"""
    import pandas as pd
    raw = np.load(DATA_DIR / "matrix_raw.npy")
    raw = np.maximum(np.asarray(raw, dtype=np.float64), 0)
    df = pd.read_csv(DATA_DIR / "loops.csv")
    top6 = df.nlargest(6, "score")
    MARGIN = 15  # ±15 bins = ±150 kb

    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    for idx, (_, loop) in enumerate(top6.iterrows()):
        ax = axes[idx // 3, idx % 3]
        bi, bj = int(loop["bin_i"]), int(loop["bin_j"])
        lo = max(0, min(bi, bj) - MARGIN)
        hi = min(500, max(bi, bj) + MARGIN + 1)
        sub = raw[lo:hi, lo:hi]
        m = np.log1p(sub)
        nonzero = m[m > 0]
        vmax = np.percentile(nonzero, 99) if len(nonzero) > 0 else 1.0
        ax.imshow(m, cmap=HIC_CMAP, aspect="equal", interpolation="none",
                  vmin=0, vmax=vmax)
        # 锦点标记
        ai, aj = bi - lo, bj - lo
        ax.plot(ai, ai, "o", color="#00CED1", markersize=10,
                markerfacecolor="none", markeredgewidth=2)
        ax.plot(aj, aj, "o", color="#00CED1", markersize=10,
                markerfacecolor="none", markeredgewidth=2)
        # loop 边界十字线
        cx = (ai + aj) / 2
        ax.axhline(y=cx, color="#4E79A7", linewidth=0.8, alpha=0.4)
        ax.axvline(x=cx, color="#4E79A7", linewidth=0.8, alpha=0.4)
        # 标题
        letter = chr(97 + idx)
        p1 = f"{loop['start1'] / 1e6:.2f}"
        p2 = f"{loop['start2'] / 1e6:.2f}"
        dist_kb = int(loop["distance"]) * 10
        ax.set_title(
            f"({letter}) {p1}–{p2} Mb  Score={loop['score']:.1f}  ({loop['confidence']})\n"
            f"Distance = {dist_kb} kb", fontsize=9)
        # 刻度
        n = hi - lo
        tp = np.linspace(0, n - 1, 3)
        tl = [f"{(REGION_START + (lo + int(t)) * RES) / 1e6:.1f}" for t in tp]
        ax.set_xticks(tp); ax.set_xticklabels(tl, fontsize=7)
        ax.set_yticks(tp); ax.set_yticklabels(tl, fontsize=7)

    fig.suptitle("Top-6 Detected Loops: Local Evidence Heatmaps (chr21, GM12878)",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIGS_DIR / "fig_local_evidence.png"
    fig.savefig(str(out), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  ✓ {out.name}")
    return out


# ══════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("生成 DCDS-S v3 论文热力图 (PNG)")
    print(f"数据源: {COOL_URI}")
    print(f"输出:   {FIGS_DIR}")
    print("=" * 60)

    gen_se_comparison_heatmap()
    gen_pipeline_overview()
    gen_local_evidence()
    print("\n✅ 完成！")


if __name__ == "__main__":
    main()
