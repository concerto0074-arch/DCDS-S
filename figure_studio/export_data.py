#!/usr/bin/env python
"""export_data.py — 一次性从 data/results 与原始 mcool 导出 7 张论文图所需的全部数据。

只需运行一次（或原始数据更新后重跑）：
    python export_data.py

输出到 figure_studio/data/：
    fig1_matrices.npz          Figure 1 的 6 个 500x500 矩阵 (chr2/chr21 x raw/bg/residual)
    fig1_meta.json             Figure 1 元信息 (标签/SE/Fit/残差能量比)
    fig2_error_bound.json      Figure 2 经验参考尺度比较 20 组 (rank, noise, ratio)
    fig3_entropy_kl.json       Figure 3 34 窗口 SE/Fit/KL + 相关性 + 5 窗口 F1
    fig4_spectral_adaptive.json Figure 4 三细胞系谱衰减/r_eff/SE/Pareto
    fig5_epsilon_sensitivity.json Figure 5 三细胞系 epsilon 扫描
    fig6_safety_valve.json     Figure 6 108 窗口安全阀散点
    fig7_cross_cellline.json   Figure 7 r_eff 分布 + 雷达图 5 项指标
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

STUDIO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STUDIO_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

RES_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"
BENCH_JSON = PROJECT_ROOT / "data" / "results" / "cross_dataset_multitool_benchmark.json"
MCOOL_PATH = PROJECT_ROOT / "data" / "raw" / "4DNFIXP4QG5B.mcool"
OUT_DIR = STUDIO_DIR / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CELL_LINES = ["GM12878", "K562", "IMR90"]


def dump(obj, name):
    path = OUT_DIR / name
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"  wrote {path.name}  ({path.stat().st_size/1024:.1f} KB)")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ────────────────────────────────────────────────────────────────
# Figure 1: SE comparison heatmap — 从 mcool 提取 + 随机化低秩背景
# (与 scripts/generate_v3_heatmap_figures.py 完全相同的计算与随机种子)
# ────────────────────────────────────────────────────────────────
def export_fig1():
    import cooler

    print("[Fig1] extracting matrices from mcool ...")
    uri = f"{MCOOL_PATH}::resolutions/10000"

    def load_region(chrom, start, end):
        c = cooler.Cooler(uri)
        mat = c.matrix(balance=False).fetch(f"{chrom}:{start}-{end}", f"{chrom}:{start}-{end}")
        mat = np.array(mat, dtype=np.float64)
        mat = (mat + mat.T) / 2.0
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
        return np.maximum(mat, 0)

    def low_rank_bg(matrix, rank=20, oversamples=10, n_iter=2, seed=42):
        n = matrix.shape[1]
        sketch = min(rank + oversamples, min(matrix.shape))
        rng = np.random.RandomState(seed)
        y = matrix @ rng.normal(size=(n, sketch))
        for _ in range(n_iter):
            y, _ = np.linalg.qr(y, mode="reduced")
            y = matrix @ (matrix.T @ y)
        q, _ = np.linalg.qr(y, mode="reduced")
        b = q.T @ matrix
        u_hat, s, vt = np.linalg.svd(b, full_matrices=False)
        u = q @ u_hat[:, :rank]
        bg = (u * s[:rank]) @ vt[:rank, :]
        bg = np.maximum((bg + bg.T) / 2.0, 0.0)
        rel = float(np.linalg.norm(matrix - bg, "fro") / (np.linalg.norm(matrix, "fro") + 1e-12))
        return bg, float(100.0 * (1.0 - rel ** 2))

    regions = [
        {"key": "chr2", "chrom": "chr2", "start": 90_000_000, "end": 95_000_000,
         "label": "chr2: 90–95 Mb", "se": 3.5208, "desc": "Low SE (clear TAD blocks)"},
        {"key": "chr21", "chrom": "chr21", "start": 33_500_000, "end": 38_500_000,
         "label": "chr21: 33.5–38.5 Mb", "se": 5.2541, "desc": "High SE (diffuse structure)"},
    ]
    arrays, meta = {}, {"resolution": 10_000, "regions": []}
    for r in regions:
        raw = load_region(r["chrom"], r["start"], r["end"])
        bg, fit = low_rank_bg(raw)
        resid = raw - bg
        res_ratio = float(np.linalg.norm(resid, "fro") ** 2 / np.linalg.norm(raw, "fro") ** 2 * 100)
        arrays[f"{r['key']}_raw"], arrays[f"{r['key']}_bg"], arrays[f"{r['key']}_resid"] = raw, bg, resid
        meta["regions"].append({**{k: r[k] for k in ("key", "label", "se", "desc", "start")},
                                "fit": fit, "residual_energy_pct": res_ratio})
        print(f"    {r['label']}: Fit={fit:.1f}%, residual energy={res_ratio:.1f}%")

    np.savez_compressed(OUT_DIR / "fig1_matrices.npz", **arrays)
    print(f"  wrote fig1_matrices.npz ({(OUT_DIR/'fig1_matrices.npz').stat().st_size/1024/1024:.1f} MB)")
    dump(meta, "fig1_meta.json")


# ────────────────────────────────────────────────────────────────
# Figure 2: HOOI-plus-tail empirical reference-scale comparison
# ────────────────────────────────────────────────────────────────
def export_fig2():
    print("[Fig2] empirical reference-scale details ...")
    d = load(RES_DIR / "rtucker_error_bound_verification.json")
    details = d["details"]
    dump({"details": details}, "fig2_error_bound.json")


# ────────────────────────────────────────────────────────────────
# Figure 3: SE-KL diagnosis (34 窗口) + 5 原始窗口 F1
# ────────────────────────────────────────────────────────────────
def export_fig3():
    print("[Fig3] 34-window SE/KL + benchmark F1 ...")
    d36 = load(RES_DIR / "se_kl_diagnosis_36win_GM12878.json")
    bench = load(BENCH_JSON)
    gm_f1 = {r["chrom"]: r["in_range_f1"] for r in bench["results"]
             if r["tool"] == "LoopSE" and r["dataset"] == "GM12878" and r["has_gt"]}
    dump({
        "tau": 5.0,
        "windows": d36["windows"],
        "correlations": d36["correlations"],
        "orig5_f1": gm_f1,
        "orig5_map": {"chr1 150-155Mb": "chr1", "chr2 90-95Mb": "chr2",
                      "chr17 40-45Mb": "chr17", "chr21 33.5-38.5Mb": "chr21",
                      "chr22 20-25Mb": "chr22"},
    }, "fig3_entropy_kl.json")


# ────────────────────────────────────────────────────────────────
# Figure 4/5: spectral adaptive (三细胞系) + epsilon sweep
# ────────────────────────────────────────────────────────────────
def export_fig45():
    print("[Fig4/5] spectral adaptive per-cell-line summaries ...")
    fig4, fig5 = {}, {}
    for name in CELL_LINES:
        s = load(RES_DIR / f"spectral_adaptive_rank_{name}.json")
        fig4[name] = {
            "region_level": [{
                "label": r["label"],
                "probe_singular_values": r["probe_singular_values"],
                "r_eff_default": r["r_eff_default"],
                "probe_entropy": r["probe_entropy"],
                "fit_rank10": r.get("fit_rank10"),
                "fit_rank20": r.get("fit_rank20"),
                "fit_rank25": r.get("fit_rank25"),
            } for r in s["region_level"]],
            "binary_adaptive": s["binary_adaptive"],
            "continuous_adaptive": s["continuous_adaptive"],
        }
        fig5[name] = {"epsilon_sweep": s["epsilon_sweep"]}
    dump({"epsilon": 0.1, "r_small": 10, "r_large": 20, "cell_lines": fig4},
         "fig4_spectral_adaptive.json")
    dump({"epsilon": 0.1, "cell_lines": fig5}, "fig5_epsilon_sensitivity.json")


# ────────────────────────────────────────────────────────────────
# Figure 6: safety-valve scatter (108 窗口)
# ────────────────────────────────────────────────────────────────
def export_fig6():
    print("[Fig6] safety-valve 36-window scans ...")
    out = {}
    for name in CELL_LINES:
        s = load(RES_DIR / f"se_safety_valve_{name}.json")
        out[name] = [{
            "label": r["label"], "probe_entropy": r["probe_entropy"],
            "r_eff": r["r_eff"], "disagreement": r.get("disagreement", False),
        } for r in s["all_regions"]]
    dump({"tau": 5.0, "r_large": 20, "cell_lines": out}, "fig6_safety_valve.json")


# ────────────────────────────────────────────────────────────────
# Figure 7: r_eff 分布 + 雷达图 5 项指标
# ────────────────────────────────────────────────────────────────
def export_fig7():
    print("[Fig7] radar metrics + r_eff distribution ...")
    combined = load(RES_DIR / "spectral_adaptive_rank_combined.json")["cell_lines"]
    srcs = {
        "GM12878": RES_DIR / "v3_real_hic_struct_entropy_results.json",
        "K562": RES_DIR / "cross_cellline_struct_entropy_K562.json",
        "IMR90": RES_DIR / "cross_cellline_struct_entropy_IMR90.json",
    }
    metrics = {}
    for name, path in srcs.items():
        o = load(path)
        c = o["global_correlations"]
        fit = c["entropy_vs_fit_all_rank_region_points"]
        err = c["entropy_vs_relative_error_all_rank_region_points"]
        cont = combined[name]["continuous_adaptive"]
        metrics[name] = {
            "se_fit_r_abs": abs(float(fit["pearson_r"])),
            "se_err_r_abs": abs(float(err["pearson_r"])),
            "neg_log10_p": -math.log10(float(fit["pearson_p"])),
            "rank_reduction_pct": float(cont["rank_reduction_pct"]),
            "fit_retention_pct": float(cont["fit_retention_pct"]),
            "r_eff_per_region": combined[name]["r_eff_per_region"],
        }
    dump({"region_labels": ["chr1", "chr2", "chr17", "chr21", "chr22"],
          "cell_lines": metrics}, "fig7_cross_cellline.json")


if __name__ == "__main__":
    print("Exporting figure data to", OUT_DIR)
    export_fig1()
    export_fig2()
    export_fig3()
    export_fig45()
    export_fig6()
    export_fig7()
    print("Done.")
