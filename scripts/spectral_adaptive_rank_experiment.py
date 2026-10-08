#!/usr/bin/env python
"""Spectral-decay-driven continuous adaptive rank selection experiment (Route B).

This script implements the continuous adaptive rank selection based on spectral
decay from the trial decomposition, as supported by Theorem 3.4's per-mode error
bound. It replaces the binary (r_small/r_large) allocation with a continuous
effective rank r_eff derived from the singular value spectrum.

Key differences from cross_cellline_struct_entropy_experiment.py:
  1. randomized_low_rank_background() returns the full singular value spectrum
  2. New effective_rank_from_spectrum() computes r_eff = min{r : Sigma sigma^2 / Sigma sigma^2 >= 1-eps}
  3. New continuous_adaptive_budget() uses r_eff instead of binary r_small/r_large
  4. Includes GM12878 in addition to K562 and IMR90
  5. SE serves as cross-validation for r_eff, not as a binary classifier
  6. Epsilon sensitivity sweep demonstrates robustness of the continuous scheme

Outputs JSON results and comparison figures for the v3.5 paper.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cooler
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from loopse.struct_entropy import StructEntropyConfig, StructEntropyEngine  # noqa: E402

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
RESOLUTION = 10_000
RANKS = [5, 10, 15, 20, 25, 30]

# Trial decomposition parameters
R_PROBE = 5
PROBE_OVERSAMPLES = 25  # high oversampling to get ~30 singular values
PROBE_N_ITER = 2

# Continuous adaptive parameters
EPSILON = 0.1        # default: retain 90% spectral energy
R_MIN = 3            # safety floor
R_MAX = 30           # safety ceiling
R_BASELINE = 25      # uniform large-rank baseline for budget comparison

# Legacy binary parameters (kept for comparison)
TAU = 4.5
R_SMALL = 10
R_LARGE = 20

# Epsilon sweep for sensitivity analysis
EPSILON_SWEEP = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]

# Output directories
OUT_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"
FIG_DIR = PROJECT_ROOT / "docs" / "DCDS-S 论文撰写" / "论文撰写v3" / "v3.7_AIMS" / "figures"

# 5 windows shared across all cell lines (chrom, start_bp, n_bins, label)
BASE_REGIONS = [
    ("1", 150_000_000, 500, "chr1 150-155Mb"),
    ("2", 90_000_000, 500, "chr2 90-95Mb"),
    ("17", 40_000_000, 500, "chr17 40-45Mb"),
    ("21", 33_500_000, 500, "chr21 33.5-38.5Mb"),
    ("22", 20_000_000, 500, "chr22 20-25Mb"),
]

CELL_LINES = {
    "GM12878": {
        "uri": f"{PROJECT_ROOT / 'data' / 'raw' / '4DNFIXP4QG5B.mcool'}::/resolutions/{RESOLUTION}",
        "chrom_prefix": "chr",
        "assembly": "GRCh38",
        "enzyme": "MboI",
        "source": "4DN 4DNFIXP4QG5B (Rao 2014)",
    },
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


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------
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
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Randomized range-finder low-rank background, returning full singular values.

    Returns:
        background:    low-rank approximation matrix (rank-truncated)
        fit_score:     reconstruction fit percentage (100 * (1 - rel_err^2))
        rel_error:     relative Frobenius error
        singular_values: FULL singular value array from the sketched SVD
                         (length = sketch_rank, NOT truncated to `rank`)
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
    # Return FULL singular values (before truncation)
    full_singular_values = s.copy()
    # Truncate for background construction
    u = q @ u_hat[:, :rank]
    s_trunc = s[:rank]
    vt_trunc = vt[:rank, :]
    background = (u * s_trunc) @ vt_trunc
    background = (background + background.T) / 2.0
    background = np.maximum(background, 0.0)
    rel_error = float(np.linalg.norm(matrix - background, "fro") / (np.linalg.norm(matrix, "fro") + 1e-12))
    fit_score = float(100.0 * (1.0 - rel_error**2))
    return background, fit_score, rel_error, full_singular_values


def effective_rank_from_spectrum(
    singular_values: np.ndarray,
    epsilon: float = 0.1,
    r_min: int = 3,
    r_max: int = 30,
) -> int:
    """Compute effective rank based on spectral energy retention.

    r_eff = min{ r : sum_{i=1}^{r} sigma_i^2 / sum_{i=1}^{N} sigma_i^2 >= 1 - eps }

    Motivated by the conditional product-subspace bound. The criterion controls
    only the discarded energy within the returned spectral prefix; it does not
    guarantee the same retention for the unobserved full spectrum.

    Args:
        singular_values: sigma_1 >= sigma_2 >= ... >= sigma_N (from randomized SVD)
        epsilon:         energy tolerance (0.1 = retain 90% spectral energy)
        r_min:           minimum rank (safety floor)
        r_max:           maximum rank (safety ceiling)

    Returns:
        r_eff: effective rank (integer in [r_min, r_max])
    """
    sv = np.asarray(singular_values, dtype=np.float64)
    sv = sv[sv > 0]  # ignore zero singular values
    if len(sv) == 0:
        return r_min
    energy = sv ** 2
    total_energy = energy.sum()
    if total_energy < 1e-15:
        return r_min
    cumsum_ratio = np.cumsum(energy) / total_energy
    # searchsorted(side='left') returns first index i where cumsum_ratio[i] >= 1-eps
    idx = int(np.searchsorted(cumsum_ratio, 1.0 - epsilon, side="left"))
    r_eff = max(idx + 1, r_min)  # +1: convert 0-indexed to 1-indexed rank
    return min(r_eff, r_max)


def compute_entropy(matrix: np.ndarray) -> tuple[float, int]:
    engine = StructEntropyEngine(StructEntropyConfig(max_levels=3, min_tad_size=5))
    result = engine.run(matrix, resolution=RESOLUTION)
    return float(result["entropy_2d"]), int(len(result["tads"]))


# ---------------------------------------------------------------------------
# Adaptive budget functions
# ---------------------------------------------------------------------------
def continuous_adaptive_budget(
    region_records: list[dict],
    epsilon: float = EPSILON,
    r_min: int = R_MIN,
    r_max: int = R_MAX,
) -> dict:
    """Spectral-decay-driven continuous adaptive rank budget.

    For each region, uses the effective rank r_eff computed from the trial
    decomposition's singular value spectrum (Theorem 3.4 error bound).
    """
    n = len(region_records)
    total_rank = 0
    adaptive_fits = []
    baseline_fits = []
    assignments = []

    for r in region_records:
        sv = r.get("probe_singular_values")
        if sv is None or len(sv) == 0:
            continue
        r_eff = effective_rank_from_spectrum(sv, epsilon, r_min, r_max)
        se = r.get("probe_entropy")

        # Look up fit at r_eff
        fit_key = f"fit_rank{r_eff}"
        fit = r.get(fit_key)
        if fit is None:
            # Try to find the closest available rank
            available_ranks = [k for k in r if k.startswith("fit_rank")]
            available_ranks_int = sorted(int(k.replace("fit_rank", "")) for k in available_ranks)
            if r_eff in available_ranks_int:
                fit = r.get(f"fit_rank{r_eff}")
            elif available_ranks_int:
                # Interpolate
                lower = max(rn for rn in available_ranks_int if rn <= r_eff) if any(rn <= r_eff for rn in available_ranks_int) else available_ranks_int[0]
                upper = min(rn for rn in available_ranks_int if rn >= r_eff) if any(rn >= r_eff for rn in available_ranks_int) else available_ranks_int[-1]
                if lower == upper:
                    fit = r.get(f"fit_rank{lower}")
                else:
                    fit_lower = r.get(f"fit_rank{lower}")
                    fit_upper = r.get(f"fit_rank{upper}")
                    if fit_lower is not None and fit_upper is not None:
                        alpha = (r_eff - lower) / (upper - lower)
                        fit = float(fit_lower * (1 - alpha) + fit_upper * alpha)

        total_rank += r_eff
        if fit is not None:
            adaptive_fits.append(fit)
        base_fit = r.get(f"fit_rank{R_BASELINE}")
        if base_fit is not None:
            baseline_fits.append(base_fit)
        assignments.append({
            "label": r["label"],
            "se": se,
            "r_eff": r_eff,
            "epsilon": epsilon,
            "adaptive_fit": fit,
            "singular_values": sv if isinstance(sv, list) else list(sv),
        })

    uniform_total = R_BASELINE * n
    mean_adaptive_fit = float(np.mean(adaptive_fits)) if adaptive_fits else None
    mean_baseline_fit = float(np.mean(baseline_fits)) if baseline_fits else None
    rank_reduction = (uniform_total - total_rank) / uniform_total * 100 if uniform_total else None
    fit_retention = (mean_adaptive_fit / mean_baseline_fit * 100) if (mean_adaptive_fit and mean_baseline_fit) else None

    return {
        "method": "spectral_decay_continuous",
        "epsilon": epsilon,
        "r_min": r_min,
        "r_max": r_max,
        "r_baseline": R_BASELINE,
        "adaptive_total_rank": total_rank,
        "uniform_baseline_total_rank": uniform_total,
        "rank_reduction_pct": rank_reduction,
        "mean_adaptive_fit_pct": mean_adaptive_fit,
        "mean_baseline_fit_pct": mean_baseline_fit,
        "fit_retention_pct": fit_retention,
        "assignments": assignments,
    }


def binary_adaptive_budget(region_records: list[dict], se_key: str = "probe_entropy") -> dict:
    """Legacy binary SE-guided adaptive rank budget (for comparison)."""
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
        "method": "binary_se_guided",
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


def epsilon_sweep(region_records: list[dict]) -> list[dict]:
    """Sweep epsilon to show sensitivity of the continuous adaptive scheme."""
    results = []
    for eps in EPSILON_SWEEP:
        budget = continuous_adaptive_budget(region_records, epsilon=eps)
        results.append({
            "epsilon": eps,
            "total_rank": budget["adaptive_total_rank"],
            "rank_reduction_pct": budget["rank_reduction_pct"],
            "mean_fit_pct": budget["mean_adaptive_fit_pct"],
            "fit_retention_pct": budget["fit_retention_pct"],
            "r_eff_per_region": [a["r_eff"] for a in budget["assignments"]],
        })
    return results


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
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
        print(f"\n[region] {label} ({region})", flush=True)
        matrix = clean_matrix(cool.matrix(balance=False).fetch(region))
        raw_entropy, raw_tads = compute_entropy(matrix)
        density = float(100.0 * np.count_nonzero(matrix) / matrix.size)

        per_rank = {}

        # --- Trial decomposition with high oversampling for spectral analysis ---
        t0 = time.time()
        bg_probe, fit_probe, err_probe, sv_probe = randomized_low_rank_background(
            matrix, R_PROBE, oversamples=PROBE_OVERSAMPLES, n_iter=PROBE_N_ITER
        )
        se_probe, n_tads_probe = compute_entropy(bg_probe)
        elapsed_probe = time.time() - t0
        print(f"  [trial] rank={R_PROBE} (p={PROBE_OVERSAMPLES}) fit={fit_probe:6.2f}% "
              f"SE={se_probe:.4f} n_sv={len(sv_probe)} time={elapsed_probe:.1f}s", flush=True)

        per_rank[R_PROBE] = {"fit": fit_probe, "err": err_probe, "entropy": se_probe, "tads": n_tads_probe}

        # --- Full RANKS sweep (excluding R_PROBE which is already done) ---
        for rank in RANKS:
            if rank == R_PROBE:
                continue
            t0 = time.time()
            bg, fit_score, rel_error, _sv = randomized_low_rank_background(matrix, rank)
            entropy_2d, n_tads = compute_entropy(bg)
            elapsed = time.time() - t0
            print(f"  rank={rank:2d} fit={fit_score:6.2f}% err={rel_error:.4f} "
                  f"H2={entropy_2d:.4f} tads={n_tads:3d} time={elapsed:.1f}s", flush=True)
            per_rank[rank] = {"fit": fit_score, "err": rel_error, "entropy": entropy_2d, "tads": n_tads}

            records.append({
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
            })

        # Also add the trial as a record
        records.append({
            "cell_line": name,
            "chrom": chrom,
            "label": label,
            "rank": R_PROBE,
            "fit_score": fit_probe,
            "relative_error": err_probe,
            "entropy_2d": se_probe,
            "n_tads": n_tads_probe,
            "raw_entropy_2d": raw_entropy,
            "raw_n_tads": raw_tads,
            "density_pct": density,
            "elapsed_sec": elapsed_probe,
        })

        # --- Compute r_eff at default epsilon ---
        r_eff = effective_rank_from_spectrum(sv_probe, EPSILON, R_MIN, R_MAX)
        print(f"  [r_eff] eps={EPSILON} -> r_eff={r_eff}", flush=True)

        # --- If r_eff not in RANKS, run decomposition at r_eff ---
        if r_eff not in RANKS:
            t0 = time.time()
            bg_eff, fit_eff, err_eff, sv_eff = randomized_low_rank_background(matrix, r_eff)
            elapsed_eff = time.time() - t0
            print(f"  [r_eff decomp] rank={r_eff} fit={fit_eff:6.2f}% time={elapsed_eff:.1f}s", flush=True)
            per_rank[r_eff] = {"fit": fit_eff, "err": err_eff, "entropy": None, "tads": None}

        # --- Build region record ---
        region_rec = {
            "cell_line": name,
            "chrom": chrom,
            "label": label,
            "density_pct": density,
            "raw_entropy_2d": raw_entropy,
            "raw_n_tads": raw_tads,
            "probe_entropy": se_probe,
            "probe_singular_values": sv_probe.tolist(),
            "r_eff_default": r_eff,
            "entropy_rank20": per_rank.get(20, {}).get("entropy"),
        }
        for rank in sorted(set(RANKS + [r_eff])):
            rk_data = per_rank.get(rank)
            if rk_data is not None:
                region_rec[f"fit_rank{rank}"] = rk_data["fit"]
                region_rec[f"err_rank{rank}"] = rk_data["err"]

        region_records.append(region_rec)

    df = pd.DataFrame(records)
    region_df = pd.DataFrame(region_records)

    # --- Compute adaptive budgets ---
    binary_budget = binary_adaptive_budget(region_records, "probe_entropy")
    continuous_budget = continuous_adaptive_budget(region_records, EPSILON, R_MIN, R_MAX)
    eps_sweep = epsilon_sweep(region_records)

    # --- Cross-validation: SE vs r_eff correlation ---
    se_values = [r["probe_entropy"] for r in region_records if r["probe_entropy"] is not None]
    r_eff_values = [r["r_eff_default"] for r in region_records]
    se_r_eff_corr = corr_pair(se_values, r_eff_values) if len(se_values) == len(r_eff_values) else None

    summary = {
        "cell_line": name,
        "assembly": cfg["assembly"],
        "enzyme": cfg["enzyme"],
        "data_source": cfg["source"],
        "input": cfg["uri"],
        "resolution": RESOLUTION,
        "ranks_sweep": RANKS,
        "regions": [list(r) for r in BASE_REGIONS],
        "methodology": "spectral_decay_continuous_adaptive (Route B)",
        "runtime_sec": float(time.time() - t_start),
        "parameters": {
            "r_probe": R_PROBE,
            "probe_oversamples": PROBE_OVERSAMPLES,
            "probe_n_iter": PROBE_N_ITER,
            "epsilon": EPSILON,
            "r_min": R_MIN,
            "r_max": R_MAX,
            "r_baseline": R_BASELINE,
        },
        "global_correlations": {
            "entropy_vs_fit_all_rank_region_points": corr_pair(df["entropy_2d"], df["fit_score"]),
            "probe_entropy_vs_fit_rank25": corr_pair(region_df["probe_entropy"], region_df[f"fit_rank{R_BASELINE}"]),
            "se_vs_r_eff": se_r_eff_corr,
        },
        "binary_adaptive": binary_budget,
        "continuous_adaptive": continuous_budget,
        "epsilon_sweep": eps_sweep,
        "region_level": region_df.to_dict("records"),
        "records": df.to_dict("records"),
    }

    out_path = OUT_DIR / f"spectral_adaptive_rank_{name}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}", flush=True)

    # Console recap
    print(f"\n--- {name} Recap ---", flush=True)
    print(f"  Binary:     rank_red={binary_budget['rank_reduction_pct']}%  fit_ret={binary_budget['fit_retention_pct']}%", flush=True)
    print(f"  Continuous: rank_red={continuous_budget['rank_reduction_pct']}%  fit_ret={continuous_budget['fit_retention_pct']}%", flush=True)
    if se_r_eff_corr:
        print(f"  SE vs r_eff: pearson_r={se_r_eff_corr['pearson_r']}", flush=True)
    for r in region_records:
        print(f"    {r['label']:>18s}  SE={r['probe_entropy']:.3f}  r_eff={r['r_eff_default']}", flush=True)
    print(f"  Epsilon sweep:", flush=True)
    for e in eps_sweep:
        print(f"    eps={e['epsilon']:.2f}  total_r={e['total_rank']}  rank_red={e['rank_reduction_pct']:.1f}%  "
              f"fit_ret={e['fit_retention_pct']:.1f}%  r_effs={e['r_eff_per_region']}", flush=True)

    return summary


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------
def make_figures(all_summaries: dict[str, dict]) -> None:
    """Generate comparison figures for the v3.6 paper."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    # Region colors: colorblind-safe (Tol muted), kept distinct from the
    # cell-line trio (steel-blue / amber / teal) to avoid cross-panel color clash
    region_color_map = {
        "chr1 150-155Mb": "#CC6677",       # rose
        "chr2 90-95Mb": "#332288",         # indigo
        "chr17 40-45Mb": "#8C564B",        # brown
        "chr21 33.5-38.5Mb": "#882255",    # wine
        "chr22 20-25Mb": "#999933",        # olive
    }
    cl_colors = {"GM12878": "#3F7EAB", "K562": "#E8A838", "IMR90": "#2A9D8F"}
    gm = all_summaries.get("GM12878")

    # --- Figure 4: Combined 2x2 spectral diagnostics + adaptive validation ---
    # Top-journal style: NO in-panel legends; ONE unified legend strip at the
    # figure bottom, grouped into Region / Cell line / Method blocks.
    from matplotlib.lines import Line2D

    cell_names = list(all_summaries.keys())
    if gm:
        grid_kw = dict(alpha=0.5, linewidth=0.5, linestyle="--", color="#D3D3D3")
        fig = plt.figure(figsize=(13.5, 10.8))
        gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.28,
                              left=0.07, right=0.98, top=0.95, bottom=0.19)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, 0])
        ax_d = fig.add_subplot(gs[1, 1])

        # (a) Spectral decay
        for r in gm["region_level"]:
            sv = np.array(r["probe_singular_values"])
            color = region_color_map.get(r["label"], "#333333")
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
            color = region_color_map.get(r["label"], "#333333")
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
            cl_color = cl_colors.get(name, "#888")
            ses, r_effs = [], []
            for r in s["region_level"]:
                se = r.get("probe_entropy")
                r_eff = r.get("r_eff_default")
                if se is not None and r_eff is not None:
                    ses.append(se)
                    r_effs.append(r_eff)
            ax_c.scatter(ses, r_effs, s=70, color=cl_color, edgecolors="black",
                         linewidth=0.5, zorder=3, alpha=0.85)
        # Key window annotations — plain offset text with white backing
        for key, text, xytext, ha in [
            ("chr2", "chr2 ($r_{\\mathrm{eff}}=8$)", (10, -3), "left"),
            ("chr21", "chr21", (-13, 0), "right"),
        ]:
            if key in gm_regions:
                r = gm_regions[key]
                ax_c.annotate(text, (r["probe_entropy"], r["r_eff_default"]),
                              fontsize=8, ha=ha, va="center", xytext=xytext,
                              textcoords="offset points", color="#444444", zorder=6,
                              bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                        ec="none", alpha=0.85))
        ax_c.axhline(y=R_SMALL, color="#B08D2E", linestyle="--", lw=1.0, alpha=0.55)
        ax_c.axhline(y=R_LARGE, color="#A84A10", linestyle="--", lw=1.0, alpha=0.55)
        trans_c = ax_c.get_yaxis_transform()  # x: axes fraction, y: data coords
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
            cl_color = cl_colors.get(name, "#888")
            ax_d.scatter(binary["adaptive_total_rank"], binary["mean_adaptive_fit_pct"],
                         marker="v", s=90, color=cl_color, zorder=4,
                         edgecolors="black", linewidth=0.6, alpha=0.85)
            ax_d.scatter(cont["adaptive_total_rank"], cont["mean_adaptive_fit_pct"],
                         marker="*", s=150, color=cl_color, zorder=5,
                         edgecolors="black", linewidth=0.6, alpha=0.9)
        # Fixed-rank references (GM12878), uniform side labels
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

        # ===== ONE unified legend strip at figure bottom =====
        region_handles = [
            Line2D([0], [0], color=c, lw=1.6, marker="o", ms=4,
                   markerfacecolor="white", markeredgecolor=c, markeredgewidth=0.9,
                   label=lbl)
            for lbl, c in region_color_map.items()
        ]
        region_handles.append(
            Line2D([0], [0], color="#555555", lw=1.2, ls="--",
                   label=f"$1-\\epsilon={1 - EPSILON:.1f}$"))
        cell_handles = [
            Line2D([0], [0], marker="o", color="none", ms=7,
                   markerfacecolor=cl_colors[n], markeredgecolor="black",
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

        fig.savefig(FIG_DIR / "fig_spectral_adaptive_overview.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {FIG_DIR / 'fig_spectral_adaptive_overview.png'}")

    # --- Figure 5: Epsilon sensitivity (two panels, three cell lines) ---
    if all_summaries:
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
        markers = {"GM12878": "o", "K562": "s", "IMR90": "^"}
        for cname, s in all_summaries.items():
            sweep = s.get("epsilon_sweep")
            if not sweep:
                continue
            eps_list = [e["epsilon"] for e in sweep]
            rank_red = [e["rank_reduction_pct"] for e in sweep]
            fit_ret = [e["fit_retention_pct"] for e in sweep]
            color = cl_colors.get(cname, "#333333")
            mk = markers.get(cname, "o")
            axL.plot(eps_list, rank_red, marker=mk, color=color, lw=1.8, ms=6,
                     markerfacecolor="white", markeredgewidth=1.1, markeredgecolor=color,
                     label=cname)
            axR.plot(eps_list, fit_ret, marker=mk, color=color, lw=1.8, ms=6,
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
        axR.set_ylabel("Fit retention (%)")
        axR.set_title(r"(b) Fit retention vs. $\epsilon$", fontweight="bold")
        axL.annotate(f"Default $\\epsilon={EPSILON}$", (EPSILON, axL.get_ylim()[1]),
                     fontsize=8, ha="left", va="top", xytext=(4, -4),
                     textcoords="offset points", color="#333333")
        axL.legend(frameon=False, fontsize=9, loc="upper left")
        fig.savefig(FIG_DIR / "fig_epsilon_sensitivity.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {FIG_DIR / 'fig_epsilon_sensitivity.png'}")

    # --- Figure 6: r_eff distribution across cell lines (single, source for combined figure) ---
    fig, ax = plt.subplots(figsize=(8.0, 3.5), constrained_layout=True)
    cell_names = list(all_summaries.keys())
    n_cells = len(cell_names)
    bar_width = 0.15
    x_positions = np.arange(len(BASE_REGIONS))
    for ci, cname in enumerate(cell_names):
        s = all_summaries[cname]
        r_effs = [r["r_eff_default"] for r in s["region_level"]]
        color = cl_colors.get(cname, "#333333")
        offset = (ci - n_cells / 2 + 0.5) * bar_width
        bars = ax.bar(x_positions + offset, r_effs, bar_width, color=color, edgecolor="black",
                      linewidth=0.5, label=cname)
        for bar, rv in zip(bars, r_effs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, str(rv),
                    ha="center", va="bottom", fontsize=7)
    ax.axhline(y=R_SMALL, color="#DE8F05", linestyle="--", lw=1.0, alpha=0.4)
    ax.axhline(y=R_LARGE, color="#D55E00", linestyle="--", lw=1.0, alpha=0.4)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([r[3].split(" ")[0] for r in BASE_REGIONS], rotation=30, ha="right")
    ax.set_ylabel("$r_{\\mathrm{eff}}$")
    ax.set_title("Effective rank $r_{\\mathrm{eff}}$ is chromosome-specific yet consistent across cell lines", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.2, linewidth=0.5, linestyle="--", axis="y")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(FIG_DIR / "fig_reff_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIG_DIR / 'fig_reff_distribution.png'}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    for name, cfg in CELL_LINES.items():
        all_summaries[name] = run_cell_line(name, cfg)

    # Generate comparison figures
    print("\n===== Generating figures =====", flush=True)
    make_figures(all_summaries)

    # Save combined summary
    combined = {
        "method": "spectral_decay_continuous_adaptive (Route B)",
        "date": time.strftime("%Y-%m-%d"),
        "parameters": {
            "r_probe": R_PROBE,
            "probe_oversamples": PROBE_OVERSAMPLES,
            "epsilon": EPSILON,
            "r_min": R_MIN,
            "r_max": R_MAX,
            "r_baseline": R_BASELINE,
            "epsilon_sweep": EPSILON_SWEEP,
        },
        "cell_lines": {},
    }
    for name, s in all_summaries.items():
        combined["cell_lines"][name] = {
            "binary_adaptive": {
                "rank_reduction_pct": s["binary_adaptive"]["rank_reduction_pct"],
                "fit_retention_pct": s["binary_adaptive"]["fit_retention_pct"],
                "total_rank": s["binary_adaptive"]["adaptive_total_rank"],
            },
            "continuous_adaptive": {
                "rank_reduction_pct": s["continuous_adaptive"]["rank_reduction_pct"],
                "fit_retention_pct": s["continuous_adaptive"]["fit_retention_pct"],
                "total_rank": s["continuous_adaptive"]["adaptive_total_rank"],
            },
            "se_vs_r_eff_corr": s["global_correlations"].get("se_vs_r_eff"),
            "r_eff_per_region": [r["r_eff_default"] for r in s["region_level"]],
        }

    combined_path = OUT_DIR / "spectral_adaptive_rank_combined.json"
    with combined_path.open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    print(f"\nSaved combined: {combined_path}")

    # Final recap
    print("\n\n========== SPECTRAL ADAPTIVE (Route B) — FINAL RECAP ==========")
    for name, s in all_summaries.items():
        binary = s["binary_adaptive"]
        cont = s["continuous_adaptive"]
        se_corr = s["global_correlations"].get("se_vs_r_eff", {})
        print(f"\n[{name}]")
        print(f"  Binary SE-adaptive:     total_r={binary['adaptive_total_rank']}  "
              f"rank_red={binary['rank_reduction_pct']:.1f}%  fit_ret={binary['fit_retention_pct']:.1f}%")
        print(f"  Continuous spectral:    total_r={cont['adaptive_total_rank']}  "
              f"rank_red={cont['rank_reduction_pct']:.1f}%  fit_ret={cont['fit_retention_pct']:.1f}%")
        if se_corr and se_corr.get("pearson_r") is not None:
            print(f"  SE vs r_eff: pearson_r={se_corr['pearson_r']:.3f}  p={se_corr['pearson_p']:.2e}")
        for r in s["region_level"]:
            print(f"    {r['label']:>18s}  SE={r['probe_entropy']:.3f}  r_eff={r['r_eff_default']}")


if __name__ == "__main__":
    main()
