#!/usr/bin/env python
"""SE safety-valve experiment: structural entropy returns to the decision chain.

This script implements the SE safety-valve mechanism where SE acts as a
minimum-rank floor for high-SE regions, complementing the spectral-decay-
driven r_eff.  It scans many genomic windows to find SE--r_eff disagreement
cases and compares three strategies:

  1. Binary SE (v3.4):  r = 10 if SE <= tau,  r = 20 if SE > tau
  2. Pure spectral (v3.5 current):  r = r_eff
  3. SE safety valve (v3.5 new):  r = max(r_eff, r_large if SE > tau else 0)

The safety valve only activates when SE and r_eff disagree (high SE but
low r_eff), providing a topological safety net for the spectral criterion.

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
PROBE_OVERSAMPLES = 25
PROBE_N_ITER = 2

# Continuous adaptive parameters
EPSILON = 0.1
R_MIN = 3
R_MAX = 30
R_BASELINE = 25

# SE safety-valve parameters
TAU = 4.5          # SE threshold used by the v3.7 manuscript
R_LARGE = 20       # minimum rank for high-SE regions (safety-valve floor)
R_SMALL = 10       # binary small rank (for comparison only)

# Output directories
OUT_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"
FIG_DIR = PROJECT_ROOT / "docs" / "DCDS-S 论文撰写" / "论文撰写v3" / "v3.6" / "figures"

# Scan regions: (chrom, start_bp, label) — 5 Mb windows (500 bins at 10 kb)
# Includes the 5 original windows + 29 new scan windows
SCAN_REGIONS = [
    # --- Original 5 windows ---
    ("1",  150_000_000, "chr1 150-155Mb"),
    ("2",   90_000_000, "chr2 90-95Mb"),
    ("17",  40_000_000, "chr17 40-45Mb"),
    ("21",  33_500_000, "chr21 33.5-38.5Mb"),
    ("22",  20_000_000, "chr22 20-25Mb"),
    # --- New scan windows ---
    ("1",   50_000_000, "chr1 50-55Mb"),
    ("1",  200_000_000, "chr1 200-205Mb"),
    ("2",   50_000_000, "chr2 50-55Mb"),
    ("2",  200_000_000, "chr2 200-205Mb"),
    ("3",   50_000_000, "chr3 50-55Mb"),
    ("3",  150_000_000, "chr3 150-155Mb"),
    ("4",   50_000_000, "chr4 50-55Mb"),
    ("4",  100_000_000, "chr4 100-105Mb"),
    ("5",   50_000_000, "chr5 50-55Mb"),
    ("5",  100_000_000, "chr5 100-105Mb"),
    ("6",   50_000_000, "chr6 50-55Mb"),
    ("6",  100_000_000, "chr6 100-105Mb"),
    ("7",   50_000_000, "chr7 50-55Mb"),
    ("7",  100_000_000, "chr7 100-105Mb"),
    ("8",   50_000_000, "chr8 50-55Mb"),
    ("8",  100_000_000, "chr8 100-105Mb"),
    ("9",   50_000_000, "chr9 50-55Mb"),
    ("9",  100_000_000, "chr9 100-105Mb"),
    ("10",  50_000_000, "chr10 50-55Mb"),
    ("10", 100_000_000, "chr10 100-105Mb"),
    ("11",  50_000_000, "chr11 50-55Mb"),
    ("11", 100_000_000, "chr11 100-105Mb"),
    ("12",  50_000_000, "chr12 50-55Mb"),
    ("12", 100_000_000, "chr12 100-105Mb"),
    ("13",  50_000_000, "chr13 50-55Mb"),
    ("14",  50_000_000, "chr14 50-55Mb"),
    ("15",  50_000_000, "chr15 50-55Mb"),
    ("16",  40_000_000, "chr16 40-45Mb"),
    ("18",  50_000_000, "chr18 50-55Mb"),
    ("19",  30_000_000, "chr19 30-35Mb"),
    ("20",  30_000_000, "chr20 30-35Mb"),
]

CELL_LINES = {
    "GM12878": {
        "uri": f"{PROJECT_ROOT / 'data' / 'raw' / '4DNFIXP4QG5B.mcool'}::/resolutions/{RESOLUTION}",
        "chrom_prefix": "chr",
        "assembly": "GRCh38",
    },
    "K562": {
        "uri": f"{PROJECT_ROOT / 'data' / 'raw' / 'K562_4DNFI4QQPDMR_MboI_GRCh38.mcool'}::/resolutions/{RESOLUTION}",
        "chrom_prefix": "chr",
        "assembly": "GRCh38",
    },
    "IMR90": {
        "uri": str(PROJECT_ROOT / "data" / "raw" / "IMR90_combined.cool"),
        "chrom_prefix": "",
        "assembly": "hg19",
    },
}


# ---------------------------------------------------------------------------
# Core functions (copied from spectral_adaptive_rank_experiment.py)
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
    """Randomized range-finder low-rank background, returning full singular values."""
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
    full_singular_values = s.copy()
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
    """r_eff = min{r : sum sigma_i^2 / sum sigma_i^2 >= 1 - epsilon}."""
    sv = np.asarray(singular_values, dtype=np.float64)
    sv = sv[sv > 0]
    if len(sv) == 0:
        return r_min
    energy = sv ** 2
    total_energy = energy.sum()
    if total_energy < 1e-15:
        return r_min
    cumsum_ratio = np.cumsum(energy) / total_energy
    idx = int(np.searchsorted(cumsum_ratio, 1.0 - epsilon, side="left"))
    r_eff = max(idx + 1, r_min)
    return min(r_eff, r_max)


def compute_entropy(matrix: np.ndarray) -> tuple[float, int]:
    engine = StructEntropyEngine(StructEntropyConfig(max_levels=3, min_tad_size=5))
    result = engine.run(matrix, resolution=RESOLUTION)
    return float(result["entropy_2d"]), int(len(result["tads"]))


# ---------------------------------------------------------------------------
# Safety-valve rank function
# ---------------------------------------------------------------------------
def safety_valve_rank(
    r_eff: int,
    se: float,
    tau: float = TAU,
    r_large: int = R_LARGE,
    r_min: int = R_MIN,
    r_max: int = R_MAX,
) -> int:
    """SE safety-valve: SE acts as minimum-rank floor for high-SE regions.

    If SE > tau (topologically diffuse), ensure r >= r_large.
    Otherwise, trust the spectral r_eff.
    """
    if se > tau:
        r_target = max(r_eff, r_large)
    else:
        r_target = r_eff
    return max(r_min, min(r_target, r_max))


# ---------------------------------------------------------------------------
# Three-strategy budget functions
# ---------------------------------------------------------------------------
def _lookup_fit(region_rec: dict, rank: int) -> float | None:
    """Look up fit at a given rank, interpolating if necessary."""
    fit = region_rec.get(f"fit_rank{rank}")
    if fit is not None and not (isinstance(fit, float) and np.isnan(fit)):
        return fit
    # Interpolate
    available = sorted(int(k.replace("fit_rank", "")) for k in region_rec if k.startswith("fit_rank"))
    available = [r for r in available if not (isinstance(region_rec.get(f"fit_rank{r}"), float) and np.isnan(region_rec.get(f"fit_rank{r}")))]
    if not available:
        return None
    if rank <= available[0]:
        return region_rec.get(f"fit_rank{available[0]}")
    if rank >= available[-1]:
        return region_rec.get(f"fit_rank{available[-1]}")
    lower = max(r for r in available if r <= rank)
    upper = min(r for r in available if r >= rank)
    if lower == upper:
        return region_rec.get(f"fit_rank{lower}")
    fl = region_rec.get(f"fit_rank{lower}")
    fu = region_rec.get(f"fit_rank{upper}")
    if fl is None or fu is None:
        return None
    alpha = (rank - lower) / (upper - lower)
    return float(fl * (1 - alpha) + fu * alpha)


def binary_se_budget(region_records: list[dict]) -> dict:
    """Strategy 1: Binary SE-guided (v3.4)."""
    total_rank = 0
    fits = []
    assignments = []
    for r in region_records:
        se = r["probe_entropy"]
        rank = R_SMALL if se <= TAU else R_LARGE
        fit = _lookup_fit(r, rank)
        total_rank += rank
        if fit is not None:
            fits.append(fit)
        assignments.append({"label": r["label"], "se": se, "rank": rank, "fit": fit})
    n = len(region_records)
    mean_fit = float(np.mean(fits)) if fits else None
    baseline_fits = [_lookup_fit(r, R_BASELINE) for r in region_records]
    baseline_fits = [f for f in baseline_fits if f is not None]
    mean_baseline = float(np.mean(baseline_fits)) if baseline_fits else None
    return {
        "method": "binary_se",
        "total_rank": total_rank,
        "mean_fit": mean_fit,
        "rank_reduction_pct": (1 - total_rank / (R_BASELINE * n)) * 100 if n else None,
        "fit_retention_pct": (mean_fit / mean_baseline * 100) if (mean_fit and mean_baseline) else None,
        "assignments": assignments,
    }


def pure_spectral_budget(region_records: list[dict]) -> dict:
    """Strategy 2: Pure spectral (v3.5 current)."""
    total_rank = 0
    fits = []
    assignments = []
    for r in region_records:
        r_eff = r["r_eff"]
        fit = _lookup_fit(r, r_eff)
        total_rank += r_eff
        if fit is not None:
            fits.append(fit)
        assignments.append({"label": r["label"], "se": r["probe_entropy"], "r_eff": r_eff, "rank": r_eff, "fit": fit})
    n = len(region_records)
    mean_fit = float(np.mean(fits)) if fits else None
    baseline_fits = [_lookup_fit(r, R_BASELINE) for r in region_records]
    baseline_fits = [f for f in baseline_fits if f is not None]
    mean_baseline = float(np.mean(baseline_fits)) if baseline_fits else None
    return {
        "method": "pure_spectral",
        "total_rank": total_rank,
        "mean_fit": mean_fit,
        "rank_reduction_pct": (1 - total_rank / (R_BASELINE * n)) * 100 if n else None,
        "fit_retention_pct": (mean_fit / mean_baseline * 100) if (mean_fit and mean_baseline) else None,
        "assignments": assignments,
    }


def safety_valve_budget(region_records: list[dict]) -> dict:
    """Strategy 3: SE safety valve (v3.5 new)."""
    total_rank = 0
    fits = []
    assignments = []
    n_activated = 0
    for r in region_records:
        r_eff = r["r_eff"]
        se = r["probe_entropy"]
        r_target = safety_valve_rank(r_eff, se)
        if r_target > r_eff:
            n_activated += 1
        fit = _lookup_fit(r, r_target)
        total_rank += r_target
        if fit is not None:
            fits.append(fit)
        assignments.append({
            "label": r["label"], "se": se, "r_eff": r_eff, "rank": r_target,
            "fit": fit, "valve_activated": r_target > r_eff,
        })
    n = len(region_records)
    mean_fit = float(np.mean(fits)) if fits else None
    baseline_fits = [_lookup_fit(r, R_BASELINE) for r in region_records]
    baseline_fits = [f for f in baseline_fits if f is not None]
    mean_baseline = float(np.mean(baseline_fits)) if baseline_fits else None
    return {
        "method": "se_safety_valve",
        "total_rank": total_rank,
        "mean_fit": mean_fit,
        "rank_reduction_pct": (1 - total_rank / (R_BASELINE * n)) * 100 if n else None,
        "fit_retention_pct": (mean_fit / mean_baseline * 100) if (mean_fit and mean_baseline) else None,
        "n_valve_activated": n_activated,
        "assignments": assignments,
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def run_scan(name: str, cfg: dict) -> dict:
    print(f"\n===== Scanning {name} ({cfg['assembly']}) =====", flush=True)
    cool = cooler.Cooler(cfg["uri"])
    prefix = cfg["chrom_prefix"]
    n_bins = 500

    region_records = []
    t_start = time.time()

    for chrom, start_bp, label in SCAN_REGIONS:
        end_bp = start_bp + n_bins * RESOLUTION
        region = f"{prefix}{chrom}:{start_bp}-{end_bp}"
        try:
            matrix = clean_matrix(cool.matrix(balance=False).fetch(region))
        except Exception as e:
            print(f"  [skip] {label}: {e}", flush=True)
            continue
        if matrix.shape[0] < n_bins:
            print(f"  [skip] {label}: matrix too small ({matrix.shape})", flush=True)
            continue

        density = float(100.0 * np.count_nonzero(matrix) / matrix.size)

        # Trial decomposition
        t0 = time.time()
        bg_probe, fit_probe, err_probe, sv_probe = randomized_low_rank_background(
            matrix, R_PROBE, oversamples=PROBE_OVERSAMPLES, n_iter=PROBE_N_ITER
        )
        se_probe, _ = compute_entropy(bg_probe)
        r_eff = effective_rank_from_spectrum(sv_probe, EPSILON, R_MIN, R_MAX)
        elapsed_probe = time.time() - t0

        # Full decomposition at standard ranks
        per_rank = {R_PROBE: fit_probe}
        for rank in RANKS:
            if rank == R_PROBE:
                continue
            bg, fit_score, _, _ = randomized_low_rank_background(matrix, rank)
            per_rank[rank] = fit_score

        # Decomposition at r_eff if not in standard ranks
        if r_eff not in per_rank:
            bg, fit_eff, _, _ = randomized_low_rank_background(matrix, r_eff)
            per_rank[r_eff] = fit_eff

        # Safety-valve rank
        r_sv = safety_valve_rank(r_eff, se_probe)
        if r_sv not in per_rank:
            bg, fit_sv, _, _ = randomized_low_rank_background(matrix, r_sv)
            per_rank[r_sv] = fit_sv

        # Build region record
        rec = {
            "label": label,
            "chrom": chrom,
            "start_bp": start_bp,
            "density_pct": density,
            "probe_entropy": se_probe,
            "probe_singular_values": sv_probe.tolist(),
            "r_eff": r_eff,
            "r_safety_valve": r_sv,
            "valve_activated": r_sv > r_eff,
            "disagreement": (se_probe > TAU and r_eff < R_LARGE),
        }
        for rank in sorted(per_rank.keys()):
            rec[f"fit_rank{rank}"] = per_rank[rank]
        region_records.append(rec)

        flag = "VALVE" if r_sv > r_eff else "      "
        print(f"  {flag} {label:>20s}  SE={se_probe:.3f}  r_eff={r_eff:2d}  r_sv={r_sv:2d}  "
              f"fit@r_eff={_lookup_fit(rec, r_eff):.1f}%  fit@r_sv={_lookup_fit(rec, r_sv):.1f}%  "
              f"({elapsed_probe:.1f}s)", flush=True)

    elapsed = time.time() - t_start
    print(f"\n  Scanned {len(region_records)} windows in {elapsed:.1f}s", flush=True)

    # Three-strategy comparison
    binary = binary_se_budget(region_records)
    spectral = pure_spectral_budget(region_records)
    valve = safety_valve_budget(region_records)

    # SE-r_eff correlation
    se_vals = [r["probe_entropy"] for r in region_records]
    reff_vals = [r["r_eff"] for r in region_records]
    se_reff_corr = corr_pair(se_vals, reff_vals)

    # Disagreement cases
    disagreements = [r for r in region_records if r["disagreement"]]

    summary = {
        "cell_line": name,
        "assembly": cfg["assembly"],
        "n_windows": len(region_records),
        "n_disagreements": len(disagreements),
        "n_valve_activated": valve["n_valve_activated"],
        "parameters": {
            "r_probe": R_PROBE,
            "probe_oversamples": PROBE_OVERSAMPLES,
            "epsilon": EPSILON,
            "r_min": R_MIN,
            "r_max": R_MAX,
            "r_baseline": R_BASELINE,
            "tau": TAU,
            "r_large": R_LARGE,
            "r_small": R_SMALL,
        },
        "se_vs_r_eff_corr": se_reff_corr,
        "strategies": {
            "binary_se": binary,
            "pure_spectral": spectral,
            "se_safety_valve": valve,
        },
        "disagreement_cases": disagreements,
        "all_regions": region_records,
    }

    out_path = OUT_DIR / f"se_safety_valve_{name}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nSaved: {out_path}", flush=True)

    # Console recap
    print(f"\n--- {name} Three-Strategy Recap ---", flush=True)
    print(f"  Binary SE:     total_r={binary['total_rank']}  "
          f"rank_red={binary['rank_reduction_pct']:.1f}%  fit_ret={binary['fit_retention_pct']:.1f}%", flush=True)
    print(f"  Pure spectral: total_r={spectral['total_rank']}  "
          f"rank_red={spectral['rank_reduction_pct']:.1f}%  fit_ret={spectral['fit_retention_pct']:.1f}%", flush=True)
    print(f"  SE safety:     total_r={valve['total_rank']}  "
          f"rank_red={valve['rank_reduction_pct']:.1f}%  fit_ret={valve['fit_retention_pct']:.1f}%  "
          f"valve_activated={valve['n_valve_activated']}/{len(region_records)}", flush=True)
    print(f"  Disagreement cases (SE>tau, r_eff<r_large): {len(disagreements)}", flush=True)
    if disagreements:
        print(f"  SE-r_eff correlation: r={se_reff_corr['pearson_r']:.3f}", flush=True)

    return summary


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figures(all_summaries: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Merge all regions from all cell lines
    all_regions = []
    for cl_name, summary in all_summaries.items():
        for r in summary["all_regions"]:
            r["cell_line"] = cl_name
            all_regions.append(r)

    CL_COLORS = {"GM12878": "#0173B2", "K562": "#DE8F05", "IMR90": "#029E73"}

    # --- Figure 1: Three-strategy Pareto comparison (all cell lines) ---
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    first_cl = list(all_summaries.keys())[0]
    for cl_name, summary in all_summaries.items():
        regions = summary["all_regions"]
        strategies = summary["strategies"]
        n = len(regions)
        # Fixed-rank baselines (only for first cell line to avoid clutter)
        if cl_name == first_cl:
            for rank in [5, 10, 15, 20, 25, 30]:
                fits = [r.get(f"fit_rank{rank}") for r in regions if r.get(f"fit_rank{rank}") is not None]
                if fits:
                    mean_fit = np.mean(fits)
                    total_r = rank * n
                    marker = "o" if rank == 5 else ("s" if rank == 10 else ("D" if rank == 15 else ("^" if rank == 20 else ("v" if rank == 25 else "P"))))
                    ax.scatter(total_r, mean_fit, marker=marker, s=40, color="#CCCCCC", zorder=2,
                               edgecolors="black", linewidth=0.3)
                    ax.annotate(f"r={rank}", (total_r, mean_fit), fontsize=7, ha="center", va="bottom")

        # Three strategies for this cell line
        bin_data = strategies["binary_se"]
        spec_data = strategies["pure_spectral"]
        valve_data = strategies["se_safety_valve"]
        cl_color = CL_COLORS.get(cl_name, "#888")
        ax.scatter(bin_data["total_rank"], bin_data["mean_fit"], marker="v", s=80, color=cl_color,
                   zorder=4, edgecolors="black", linewidth=0.5, alpha=0.7)
        ax.scatter(spec_data["total_rank"], spec_data["mean_fit"], marker="*", s=120, color=cl_color,
                   zorder=5, edgecolors="black", linewidth=0.5, alpha=0.8)
        ax.scatter(valve_data["total_rank"], valve_data["mean_fit"], marker="D", s=70, color=cl_color,
                   zorder=6, edgecolors="black", linewidth=0.5, alpha=0.7, label=cl_name)

    # Strategy legend entries
    ax.scatter([], [], marker="v", s=80, color="#666", label="Binary SE-guided")
    ax.scatter([], [], marker="*", s=120, color="#666", label="Continuous spectral-adaptive")
    ax.scatter([], [], marker="D", s=70, color="#666", label="SE safety valve")

    ax.set_xlabel("Total rank budget")
    ax.set_ylabel("Mean fit (%)")
    ax.set_title("Three-Strategy Pareto Comparison (3 cell lines)", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.5, linestyle="--")
    ax.legend(frameon=False, fontsize=7, loc="lower right", ncol=2)
    fig.savefig(FIG_DIR / "fig_safety_valve_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIG_DIR / 'fig_safety_valve_pareto.png'}")

    # --- Figure 2: SE vs r_eff scatter with safety-valve zone (all cell lines) ---
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    ax.axvspan(TAU, 7, alpha=0.08, color="#D55E00", zorder=0)
    ax.axhline(y=R_LARGE, color="#D55E00", linestyle="--", lw=1.0, alpha=0.5)
    ax.axvline(x=TAU, color="#333333", linestyle="--", lw=1.0, alpha=0.5)

    plotted_labels = set()
    for r in all_regions:
        se = r["probe_entropy"]
        r_eff = r["r_eff"]
        is_disagree = r["disagreement"]
        cl = r["cell_line"]
        if is_disagree:
            color = "#D55E00"
            marker = "X"
            size = 80
            alpha = 0.9
        else:
            color = CL_COLORS.get(cl, "#888")
            marker = "o"
            size = 35
            alpha = 0.6
        label = cl if cl not in plotted_labels and not is_disagree else None
        if label:
            plotted_labels.add(cl)
        ax.scatter(se, r_eff, marker=marker, s=size, color=color, edgecolors="black",
                   linewidth=0.3, zorder=3, alpha=alpha, label=label)

    ax.annotate("Safety-valve\nzone", xy=(5.6, 12.5), fontsize=8, ha="left", va="center", color="#D55E00",
                fontstyle="italic", alpha=0.8)
    ax.set_xlabel("Structural entropy (probe $r_0=5$)")
    ax.set_ylabel("Effective rank $r_{\\mathrm{eff}}$")
    ax.set_title("SE-$r_{\\mathrm{eff}}$ safety-valve activation map", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.5, linestyle="--")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(FIG_DIR / "fig_se_reff_scatter_safety.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIG_DIR / 'fig_se_reff_scatter_safety.png'}")

    # --- Figure 3: Disagreement case study (if any) ---
    all_disagreements = []
    for cl_name, summary in all_summaries.items():
        for d in summary["disagreement_cases"]:
            d["cell_line"] = cl_name
            all_disagreements.append(d)
    if all_disagreements:
        best_case = max(all_disagreements, key=lambda r: R_LARGE - r["r_eff"])
        fig, ax = plt.subplots(figsize=(6.0, 4.2), constrained_layout=True)
        ranks_avail = sorted(int(k.replace("fit_rank", "")) for k in best_case if k.startswith("fit_rank"))
        fits = [best_case[f"fit_rank{r}"] for r in ranks_avail]
        ax.plot(ranks_avail, fits, "o-", color="#0173B2", lw=2, ms=6, label="Fit curve", zorder=3)
        r_eff = best_case["r_eff"]
        r_sv = best_case["r_safety_valve"]
        fit_eff = _lookup_fit(best_case, r_eff)
        fit_sv = _lookup_fit(best_case, r_sv)
        ax.axvline(x=r_eff, color="#0173B2", linestyle=":", lw=1.5, alpha=0.7)
        ax.axvline(x=r_sv, color="#D55E00", linestyle=":", lw=1.5, alpha=0.7)
        ax.scatter([r_eff], [fit_eff], marker="*", s=150, color="#0173B2", zorder=5,
                   edgecolors="black", linewidth=0.6, label=f"$r_{{eff}}$={r_eff} (fit={fit_eff:.1f}%)")
        ax.scatter([r_sv], [fit_sv], marker="D", s=100, color="#D55E00", zorder=5,
                   edgecolors="black", linewidth=0.6, label=f"$r_{{sv}}$={r_sv} (fit={fit_sv:.1f}%)")
        ax.axvspan(r_eff, r_sv, alpha=0.1, color="#D55E00", zorder=0)
        ax.annotate(f"+{fit_sv - fit_eff:.1f}%", xy=((r_eff + r_sv) / 2, (fit_eff + fit_sv) / 2),
                    fontsize=10, ha="center", va="center", color="#D55E00", fontweight="bold")
        ax.set_xlabel("Rank $r$")
        ax.set_ylabel("Reconstruction fit (%)")
        ax.set_title(f"Safety-Valve Rescue: {best_case['label']} ({best_case['cell_line']})\n"
                     f"(SE={best_case['probe_entropy']:.2f}, $r_{{eff}}$={r_eff} $\\rightarrow$ $r_{{sv}}$={r_sv})",
                     fontweight="bold", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linewidth=0.5, linestyle="--")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.savefig(FIG_DIR / "fig_safety_valve_case.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {FIG_DIR / 'fig_safety_valve_case.png'}")
    else:
        print("  [warn] No disagreement cases found, skipping case study figure")

    # --- Figure 4: Per-window rank assignment (skip for multi-cell-line) ---
    if len(all_summaries) == 1:
        summary = list(all_summaries.values())[0]
        regions = summary["all_regions"]
        strategies = summary["strategies"]
        fig, ax = plt.subplots(figsize=(10, 4.0), constrained_layout=True)
        labels = [r["label"].split(" ")[0] + " " + r["label"].split(" ")[1][:3] for r in regions]
        x = np.arange(len(regions))
        w = 0.25
        bin_ranks = [a["rank"] for a in strategies["binary_se"]["assignments"]]
        spec_ranks = [a["rank"] for a in strategies["pure_spectral"]["assignments"]]
        valve_ranks = [a["rank"] for a in strategies["se_safety_valve"]["assignments"]]
        disagree_flags = [r["disagreement"] for r in regions]
        ax.bar(x - w, bin_ranks, w, color="#DE8F05", edgecolor="black", linewidth=0.4, label="Binary SE")
        ax.bar(x, spec_ranks, w, color="#0173B2", edgecolor="black", linewidth=0.4, label="Pure spectral")
        ax.bar(x + w, valve_ranks, w, color="#D55E00", edgecolor="black", linewidth=0.4, label="SE safety valve")
        for i, is_dis in enumerate(disagree_flags):
            if is_dis:
                ax.axvspan(i - 0.5, i + 0.5, alpha=0.08, color="#D55E00", zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Assigned rank")
        ax.set_title("Per-Window Rank Assignment", fontweight="bold", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.2, linewidth=0.5, linestyle="--", axis="y")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        fig.savefig(FIG_DIR / "fig_safety_valve_ranks.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {FIG_DIR / 'fig_safety_valve_ranks.png'}")
    else:
        print("  [skip] Per-window bar chart skipped for multi-cell-line (108 windows too dense)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    for name, cfg in CELL_LINES.items():
        all_summaries[name] = run_scan(name, cfg)

    print("\n===== Generating figures (merged 3 cell lines) =====", flush=True)
    make_figures(all_summaries)

    # Save combined summary
    combined = {
        "method": "se_safety_valve_experiment",
        "date": time.strftime("%Y-%m-%d"),
        "parameters": {
            "r_probe": R_PROBE,
            "probe_oversamples": PROBE_OVERSAMPLES,
            "epsilon": EPSILON,
            "tau": TAU,
            "r_large": R_LARGE,
            "r_small": R_SMALL,
            "r_min": R_MIN,
            "r_max": R_MAX,
            "r_baseline": R_BASELINE,
        },
        "cell_lines": {},
    }
    for name, s in all_summaries.items():
        combined["cell_lines"][name] = {
            "n_windows": s["n_windows"],
            "n_disagreements": s["n_disagreements"],
            "n_valve_activated": s["n_valve_activated"],
            "binary_se": {
                "total_rank": s["strategies"]["binary_se"]["total_rank"],
                "rank_reduction_pct": s["strategies"]["binary_se"]["rank_reduction_pct"],
                "fit_retention_pct": s["strategies"]["binary_se"]["fit_retention_pct"],
            },
            "pure_spectral": {
                "total_rank": s["strategies"]["pure_spectral"]["total_rank"],
                "rank_reduction_pct": s["strategies"]["pure_spectral"]["rank_reduction_pct"],
                "fit_retention_pct": s["strategies"]["pure_spectral"]["fit_retention_pct"],
            },
            "se_safety_valve": {
                "total_rank": s["strategies"]["se_safety_valve"]["total_rank"],
                "rank_reduction_pct": s["strategies"]["se_safety_valve"]["rank_reduction_pct"],
                "fit_retention_pct": s["strategies"]["se_safety_valve"]["fit_retention_pct"],
                "n_valve_activated": s["strategies"]["se_safety_valve"]["n_valve_activated"],
            },
            "se_vs_r_eff_corr": s["se_vs_r_eff_corr"],
        }

    combined_path = OUT_DIR / "se_safety_valve_combined.json"
    with combined_path.open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nSaved combined: {combined_path}")

    # Final recap
    print("\n\n========== SE SAFETY VALVE — FINAL RECAP ==========")
    for name, s in all_summaries.items():
        print(f"\n[{name}]")
        print(f"  Windows scanned: {s['n_windows']}")
        print(f"  Disagreement cases: {s['n_disagreements']}")
        print(f"  Valve activated: {s['n_valve_activated']}")
        for strategy_name, strategy_data in s["strategies"].items():
            print(f"  {strategy_name:>20s}: total_r={strategy_data['total_rank']}  "
                  f"rank_red={strategy_data['rank_reduction_pct']:.1f}%  "
                  f"fit_ret={strategy_data['fit_retention_pct']:.1f}%")
        if s["disagreement_cases"]:
            print(f"\n  Disagreement cases detail:")
            for d in s["disagreement_cases"]:
                fit_eff = _lookup_fit(d, d["r_eff"])
                fit_sv = _lookup_fit(d, d["r_safety_valve"])
                print(f"    {d['label']:>20s}  SE={d['probe_entropy']:.3f}  r_eff={d['r_eff']}  "
                      f"r_sv={d['r_safety_valve']}  fit@r_eff={fit_eff:.1f}%  fit@r_sv={fit_sv:.1f}%  "
                      f"improvement=+{fit_sv - fit_eff:.1f}%")


if __name__ == "__main__":
    main()
