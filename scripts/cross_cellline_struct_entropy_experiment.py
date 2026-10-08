#!/usr/bin/env python
"""Cross-cell-line structural-entropy -> adaptive-rank closed-loop experiment.

This mirrors scripts/v3_real_hic_struct_entropy_experiment.py (GM12878) exactly,
but runs the SAME methodology on two additional independent cell lines:

  * K562  (4DN MboI, GRCh38)  -- same enzyme + assembly as GM12878 Rao2014.
  * IMR90 (combined, hg19)    -- different assembly; honest caveat noted.

For each cell line we reproduce the full core loop used for GM12878:
  Stage 1: randomized low-rank probe backgrounds at ranks [5,10,15,20,25,30].
  Stage 2: 2D structural entropy of each background + reconstruction fit.
  Then: SE-guided adaptive rank assignment (SE<=tau -> r_small, else r_large)
        and the resulting rank-budget saving vs. a uniform large-rank baseline.

Outputs one JSON per cell line under data/results/tensor_math/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from loopse.struct_entropy import StructEntropyConfig, StructEntropyEngine  # noqa: E402

RESOLUTION = 10_000
RANKS = [5, 10, 15, 20, 25, 30]

# SE-guided adaptive rank rule (identical to GM12878 / generate_tau_sensitivity.py)
TAU = 4.5
R_SMALL = 10
R_LARGE = 20
R_BASELINE = 25  # uniform large-rank baseline for budget comparison
R_PROBE = 5      # two-stage probe rank whose background SE drives the decision

OUT_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"

# 5 windows shared with the GM12878 core experiment (chrom, start_bp, n_bins, label)
BASE_REGIONS = [
    ("1", 150_000_000, 500, "chr1 150-155Mb"),
    ("2", 90_000_000, 500, "chr2 90-95Mb"),
    ("17", 40_000_000, 500, "chr17 40-45Mb"),
    ("21", 33_500_000, 500, "chr21 33.5-38.5Mb"),
    ("22", 20_000_000, 500, "chr22 20-25Mb"),
]

CELL_LINES = {
    "K562": {
        "uri": f"{PROJECT_ROOT / 'data' / 'raw' / 'K562_4DNFI4QQPDMR_MboI_GRCh38.mcool'}::/resolutions/{RESOLUTION}",
        "chrom_prefix": "chr",
        "assembly": "GRCh38",
        "enzyme": "MboI",
        "source": "4DN 4DNFI4QQPDMR",
    },
    "IMR90": {
        "uri": str(PROJECT_ROOT / "data" / "raw" / "IMR90_combined.cool"),
        "chrom_prefix": "",
        "assembly": "hg19",
        "enzyme": "combined",
        "source": "4DN IMR90_combined",
    },
}


def clean_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = (matrix + matrix.T) / 2.0
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(matrix, 0.0)


def corr_pair(x, y) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
        return {"pearson_r": None, "pearson_p": None, "spearman_r": None, "spearman_p": None}
    pr = stats.pearsonr(x[mask], y[mask])
    sr = stats.spearmanr(x[mask], y[mask])
    return {
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman_r": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }


def randomized_low_rank_background(
    matrix: np.ndarray,
    rank: int,
    oversamples: int = 10,
    n_iter: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, float, float]:
    """Randomized range-finder low-rank background for a K=1 contact tensor.

    Identical to the GM12878 manuscript script.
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
    return background, fit_score, rel_error


def compute_entropy(matrix: np.ndarray) -> tuple[float, int]:
    engine = StructEntropyEngine(StructEntropyConfig(max_levels=3, min_tad_size=5))
    result = engine.run(matrix, resolution=RESOLUTION)
    return float(result["entropy_2d"]), int(len(result["tads"]))


def adaptive_budget(region_records: list[dict], se_key: str) -> dict:
    """SE-guided adaptive-rank budget vs. uniform R_BASELINE baseline.

    se_key selects which SE drives the decision: 'probe_entropy' (SE of the
    rank-5 probe background, the true two-stage variable) or 'raw_entropy_2d'.
    """
    n = len(region_records)
    total_rank = 0
    adaptive_fits = []
    baseline_fits = []
    assignments = []
    for r in region_records:
        se = r.get(se_key)
        if se is None:
            continue
        if se <= TAU:
            assigned = R_SMALL
            fit = r.get(f"fit_rank{R_SMALL}")
        else:
            assigned = R_LARGE
            fit = r.get(f"fit_rank{R_LARGE}")
        total_rank += assigned
        if fit is not None:
            adaptive_fits.append(fit)
        base_fit = r.get(f"fit_rank{R_BASELINE}")
        if base_fit is not None:
            baseline_fits.append(base_fit)
        assignments.append({"label": r["label"], "se": se, "assigned_rank": assigned, "adaptive_fit": fit})
    uniform_total = R_BASELINE * n
    mean_adaptive_fit = float(np.mean(adaptive_fits)) if adaptive_fits else None
    mean_baseline_fit = float(np.mean(baseline_fits)) if baseline_fits else None
    rank_reduction = (uniform_total - total_rank) / uniform_total * 100 if uniform_total else None
    fit_retention = (mean_adaptive_fit / mean_baseline_fit * 100) if (mean_adaptive_fit and mean_baseline_fit) else None
    return {
        "se_key": se_key,
        "tau": TAU,
        "r_small": R_SMALL,
        "r_large": R_LARGE,
        "r_baseline": R_BASELINE,
        "adaptive_total_rank": total_rank,
        "uniform_baseline_total_rank": uniform_total,
        "rank_reduction_pct": rank_reduction,
        "mean_adaptive_fit_pct": mean_adaptive_fit,
        "mean_baseline_fit_pct": mean_baseline_fit,
        "fit_retention_pct": fit_retention,
        "assignments": assignments,
    }


def run_cell_line(name: str, cfg: dict) -> dict:
    print(f"\n===== {name} ({cfg['assembly']}, {cfg['enzyme']}) =====", flush=True)
    cool = cooler.Cooler(cfg["uri"])
    prefix = cfg["chrom_prefix"]

    records = []
    region_records = []
    t_start = time.time()
    for chrom, start_bp, n_bins, label in BASE_REGIONS:
        end_bp = start_bp + n_bins * RESOLUTION
        region = f"{prefix}{chrom}:{start_bp}-{end_bp}"
        print(f"[region] {label} ({region})", flush=True)
        matrix = clean_matrix(cool.matrix(balance=False).fetch(region))
        raw_entropy, raw_tads = compute_entropy(matrix)
        density = float(100.0 * np.count_nonzero(matrix) / matrix.size)

        per_rank = {}
        for rank in RANKS:
            t0 = time.time()
            background, fit_score, rel_error = randomized_low_rank_background(matrix, rank)
            entropy_2d, n_tads = compute_entropy(background)
            elapsed = time.time() - t0
            print(
                f"  rank={rank:2d} fit={fit_score:6.2f}% err={rel_error:.4f} "
                f"H2={entropy_2d:.4f} tads={n_tads:3d} time={elapsed:.1f}s",
                flush=True,
            )
            per_rank[rank] = {"fit": fit_score, "err": rel_error, "entropy": entropy_2d, "tads": n_tads}
            records.append(
                {
                    "cell_line": name,
                    "chrom": chrom,
                    "label": label,
                    "rank": rank,
                    "fit_score": fit_score,
                    "relative_error": rel_error,
                    "entropy_2d": entropy_2d,
                    "n_tads": n_tads,
                    "raw_entropy_2d": raw_entropy,
                    "raw_n_tads": raw_tads,
                    "density_pct": density,
                    "elapsed_sec": elapsed,
                }
            )

        region_records.append(
            {
                "cell_line": name,
                "chrom": chrom,
                "label": label,
                "density_pct": density,
                "raw_entropy_2d": raw_entropy,
                "raw_n_tads": raw_tads,
                "probe_entropy": per_rank[R_PROBE]["entropy"],
                "entropy_rank20": per_rank[20]["entropy"],
                "fit_rank5": per_rank[5]["fit"],
                "fit_rank10": per_rank[10]["fit"],
                "fit_rank15": per_rank[15]["fit"],
                "fit_rank20": per_rank[20]["fit"],
                "fit_rank25": per_rank[25]["fit"],
                "fit_rank30": per_rank[30]["fit"],
            }
        )

    df = pd.DataFrame(records)
    region_df = pd.DataFrame(region_records)

    summary = {
        "cell_line": name,
        "assembly": cfg["assembly"],
        "enzyme": cfg["enzyme"],
        "data_source": cfg["source"],
        "input": cfg["uri"],
        "resolution": RESOLUTION,
        "ranks": RANKS,
        "regions": [list(r) for r in BASE_REGIONS],
        "methodology": "identical to GM12878 v3_real_hic_struct_entropy_experiment.py",
        "runtime_sec": float(time.time() - t_start),
        "global_correlations": {
            "entropy_vs_fit_all_rank_region_points": corr_pair(df["entropy_2d"], df["fit_score"]),
            "entropy_vs_relative_error_all_rank_region_points": corr_pair(df["entropy_2d"], df["relative_error"]),
            "raw_entropy_vs_fit_rank20": corr_pair(region_df["raw_entropy_2d"], region_df["fit_rank20"]),
            "probe_entropy_vs_fit_rank20": corr_pair(region_df["probe_entropy"], region_df["fit_rank20"]),
        },
        "adaptive_rank_by_probe_entropy": adaptive_budget(region_records, "probe_entropy"),
        "adaptive_rank_by_raw_entropy": adaptive_budget(region_records, "raw_entropy_2d"),
        "region_level": region_df.to_dict("records"),
        "records": df.to_dict("records"),
    }

    out_path = OUT_DIR / f"cross_cellline_struct_entropy_{name}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}", flush=True)
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_summary = {}
    for name, cfg in CELL_LINES.items():
        all_summary[name] = run_cell_line(name, cfg)

    # Console recap for quick inspection
    print("\n\n========== CROSS-CELL-LINE RECAP ==========")
    for name, s in all_summary.items():
        gc = s["global_correlations"]["entropy_vs_fit_all_rank_region_points"]
        ab = s["adaptive_rank_by_probe_entropy"]
        print(f"\n[{name}] ({s['assembly']}, {s['enzyme']})")
        print(f"  entropy_vs_fit  pearson_r={gc['pearson_r']}  p={gc['pearson_p']}")
        print(f"  adaptive(probe SE): rank_reduction={ab['rank_reduction_pct']}%  "
              f"fit_retention={ab['fit_retention_pct']}%")
        for r in s["region_level"]:
            print(f"    {r['label']:>18s}  rawSE={r['raw_entropy_2d']:.3f} probeSE={r['probe_entropy']:.3f} "
                  f"fit_r20={r['fit_rank20']:.1f}%")


if __name__ == "__main__":
    main()
