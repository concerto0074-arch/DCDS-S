#!/usr/bin/env python
"""r0 (probe rank) sensitivity scan for the two-stage adaptive rank pipeline.

The paper fixes the Stage-1 probe rank at r0 = 5 (with large oversampling p = 25)
and then derives a continuous effective rank r_eff from the sketched singular-value
spectrum (Stage 2, epsilon = 0.1), with the SE_2 safety valve (tau = 4.5,
r_large = 20) as a topological guard.

A natural reviewer question is: how sensitive are the final quantities (r_eff, the
fit at r_eff, the probe SE that drives the safety valve, and the safety-valve
decision) to the arbitrary choice of the minimal probe rank r0?

This script sweeps r0 in {3,4,5,6,8,10} while holding p, q, epsilon, tau, r_large,
r_min, r_max fixed at the paper defaults, and records per (cell line, window, r0):
    - probe_entropy : SE_2 computed on the rank-r0 probe background
    - r_eff         : effective rank from the sketched spectrum (epsilon = 0.1)
    - fit_at_reff   : reconstruction fit (%) at r_eff
    - r_final       : safety-valve-adjusted rank
    - sv_triggered  : whether the safety valve raised the rank above r_eff

It reuses the exact data loading and core routines of
scripts/spectral_adaptive_rank_experiment.py so the numbers are directly
comparable to Table tab:se_adaptive.

Output: data/results/tensor_math/r0_sensitivity_scan.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cooler
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

# Reuse the exact pipeline building blocks from the main experiment so that the
# data loading, randomized range finder, spectral r_eff rule, fit definition and
# structural-entropy computation are identical to Table tab:se_adaptive.
from spectral_adaptive_rank_experiment import (  # noqa: E402
    BASE_REGIONS,
    CELL_LINES,
    RESOLUTION,
    clean_matrix,
    compute_entropy,
    corr_pair,
    effective_rank_from_spectrum,
    randomized_low_rank_background,
)

# ---------------------------------------------------------------------------
# Parameters (everything except r0 is held at the paper default)
# ---------------------------------------------------------------------------
R0_GRID = [3, 4, 5, 6, 8, 10]

PROBE_OVERSAMPLES = 25  # p, held fixed in the "fixed_p" mode (paper default)
PROBE_N_ITER = 2        # q, held fixed (paper default)
L_TOTAL = 30            # total sketch budget L = r0 + p in the "fixed_L" mode

# Two sketch designs are compared:
#   "fixed_p": p held at 25 -> sketch size L = r0 + 25 grows with r0
#   "fixed_L": L held at 30 -> p = 30 - r0, sketch dimension is constant
SKETCH_MODES = ["fixed_p", "fixed_L"]

EPSILON = 0.1           # spectral energy tolerance (retain 90%)
R_MIN = 3
R_MAX = 30
R_BASELINE = 25         # uniform large-rank baseline for budget comparison

TAU = 4.5               # SE safety-valve threshold used in v3.7
R_LARGE = 20            # safety-valve floor when SE > tau

OUT_DIR = PROJECT_ROOT / "data" / "results" / "tensor_math"


def probe_p_for(r0: int, mode: str) -> int:
    """Oversampling p for a given r0 under the chosen sketch design."""
    if mode == "fixed_p":
        return PROBE_OVERSAMPLES
    if mode == "fixed_L":
        # Keep the sketch dimension L = r0 + p constant; guard a small floor.
        return max(L_TOTAL - r0, 4)
    raise ValueError(f"unknown sketch mode: {mode}")


def safety_valve_rank(r_eff: int, se: float, tau: float, r_large: int,
                      r_min: int, r_max: int) -> int:
    """Same safety-valve rule as scripts/safety_valve_sensitivity.py."""
    if se > tau:
        r_target = max(r_eff, r_large)
    else:
        r_target = r_eff
    return max(r_min, min(r_target, r_max))


def scan_cell_line(name: str, cfg: dict, mode: str) -> dict:
    print(f"\n===== {name} ({cfg['assembly']}, {cfg['enzyme']}) [{mode}] =====", flush=True)
    cool = cooler.Cooler(cfg["uri"])
    prefix = cfg["chrom_prefix"]
    t_start = time.time()

    # Pre-load and clean each window matrix once (independent of r0).
    windows = []
    for chrom, start_bp, n_bins, label in BASE_REGIONS:
        end_bp = start_bp + n_bins * RESOLUTION
        region = f"{prefix}{chrom}:{start_bp}-{end_bp}"
        matrix = clean_matrix(cool.matrix(balance=False).fetch(region))
        windows.append((label, matrix))
        print(f"  [loaded] {label:>18s}  shape={matrix.shape}", flush=True)

    per_r0 = []
    # window_label -> list of r_eff across r0 (for stability summary)
    reff_by_window: dict[str, list[int]] = {lbl: [] for lbl, _ in windows}
    fit_by_window: dict[str, list[float]] = {lbl: [] for lbl, _ in windows}

    for r0 in R0_GRID:
        p = probe_p_for(r0, mode)
        assignments = []
        se_vals, reff_vals, fit_vals, final_vals = [], [], [], []
        n_trigger = 0

        for label, matrix in windows:
            # --- Stage 1: probe decomposition at rank r0 with oversampling p ---
            bg_probe, _fit_probe, _err, sv_probe = randomized_low_rank_background(
                matrix, r0, oversamples=p, n_iter=PROBE_N_ITER
            )
            se_probe, _n_tads = compute_entropy(bg_probe)

            # --- Stage 2: effective rank from the sketched spectrum ---
            r_eff = effective_rank_from_spectrum(sv_probe, EPSILON, R_MIN, R_MAX)

            # --- Fit at r_eff (default oversampling, as in the RANKS sweep) ---
            _bg_eff, fit_eff, _err_eff, _sv_eff = randomized_low_rank_background(
                matrix, r_eff
            )

            # --- Safety valve ---
            r_final = safety_valve_rank(r_eff, se_probe, TAU, R_LARGE, R_MIN, R_MAX)
            triggered = r_final > r_eff
            if triggered:
                n_trigger += 1

            assignments.append({
                "label": label,
                "probe_entropy": se_probe,
                "r_eff": r_eff,
                "fit_at_reff": fit_eff,
                "r_final": r_final,
                "sv_triggered": triggered,
                "n_singular_values": int(len(sv_probe)),
            })
            se_vals.append(se_probe)
            reff_vals.append(r_eff)
            fit_vals.append(fit_eff)
            final_vals.append(r_final)
            reff_by_window[label].append(r_eff)
            fit_by_window[label].append(fit_eff)

            print(f"  r0={r0:2d} p={p:2d}  {label:>18s}  SE={se_probe:6.3f}  "
                  f"r_eff={r_eff:2d}  fit@r_eff={fit_eff:6.2f}%  "
                  f"r_final={r_final:2d}{'  [SV]' if triggered else ''}", flush=True)

        uniform_total = R_BASELINE * len(windows)
        adaptive_total = int(sum(reff_vals))
        rank_reduction = (uniform_total - adaptive_total) / uniform_total * 100
        se_reff_corr = corr_pair(se_vals, reff_vals)

        per_r0.append({
            "r0": r0,
            "probe_oversamples": p,
            "sketch_size": r0 + p,
            "probe_n_iter": PROBE_N_ITER,
            "epsilon": EPSILON,
            "adaptive_total_rank": adaptive_total,
            "uniform_baseline_total_rank": uniform_total,
            "rank_reduction_pct": rank_reduction,
            "mean_r_eff": float(np.mean(reff_vals)),
            "mean_fit_at_reff_pct": float(np.mean(fit_vals)),
            "mean_probe_entropy": float(np.mean(se_vals)),
            "safety_valve_triggers": n_trigger,
            "se_vs_r_eff_corr": se_reff_corr,
            "assignments": assignments,
        })

    # --- Cross-r0 stability per window ---
    window_stability = []
    for label, _ in windows:
        reffs = reff_by_window[label]
        fits = fit_by_window[label]
        window_stability.append({
            "label": label,
            "r_eff_values": reffs,
            "r_eff_min": int(min(reffs)),
            "r_eff_max": int(max(reffs)),
            "r_eff_range": int(max(reffs) - min(reffs)),
            "r_eff_std": float(np.std(reffs)),
            "fit_range_pct": float(max(fits) - min(fits)),
            "fit_std_pct": float(np.std(fits)),
        })

    summary = {
        "cell_line": name,
        "assembly": cfg["assembly"],
        "enzyme": cfg["enzyme"],
        "data_source": cfg["source"],
        "input": cfg["uri"],
        "resolution": RESOLUTION,
        "sketch_mode": mode,
        "r0_grid": R0_GRID,
        "fixed_parameters": {
            "probe_oversamples": PROBE_OVERSAMPLES if mode == "fixed_p" else None,
            "sketch_budget_L": L_TOTAL if mode == "fixed_L" else None,
            "probe_n_iter": PROBE_N_ITER,
            "epsilon": EPSILON,
            "r_min": R_MIN,
            "r_max": R_MAX,
            "r_baseline": R_BASELINE,
            "tau": TAU,
            "r_large": R_LARGE,
        },
        "regions": [list(r) for r in BASE_REGIONS],
        "runtime_sec": float(time.time() - t_start),
        "per_r0": per_r0,
        "window_stability": window_stability,
    }

    out_path = OUT_DIR / f"r0_sensitivity_scan_{mode}_{name}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}", flush=True)

    # Console recap
    print(f"\n--- {name} [{mode}] r0-stability recap ---", flush=True)
    for w in window_stability:
        print(f"  {w['label']:>18s}  r_eff in [{w['r_eff_min']},{w['r_eff_max']}] "
              f"(range={w['r_eff_range']}, std={w['r_eff_std']:.2f})  "
              f"fit spread={w['fit_range_pct']:.2f}pp", flush=True)
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {mode: {} for mode in SKETCH_MODES}
    for mode in SKETCH_MODES:
        for name, cfg in CELL_LINES.items():
            try:
                all_results[mode][name] = scan_cell_line(name, cfg, mode)
            except Exception as exc:  # pragma: no cover - data availability guard
                print(f"[WARN] {name} [{mode}] skipped: {exc}", flush=True)

    # Combined output (both modes)
    combined_path = OUT_DIR / "r0_sensitivity_scan.json"
    with combined_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved combined: {combined_path}", flush=True)

    # Final cross-cell-line recap
    print("\n\n========== r0 SENSITIVITY — FINAL RECAP ==========", flush=True)
    for mode in SKETCH_MODES:
        print(f"\n########## sketch mode: {mode} ##########", flush=True)
        for name, s in all_results[mode].items():
            print(f"\n[{name}]", flush=True)
            for row in s["per_r0"]:
                corr = row["se_vs_r_eff_corr"].get("pearson_r")
                corr_str = f"{corr:.3f}" if corr is not None else "n/a"
                print(f"  r0={row['r0']:2d} L={row['sketch_size']:2d}  "
                      f"total_r={row['adaptive_total_rank']:3d}  "
                      f"rank_red={row['rank_reduction_pct']:5.1f}%  "
                      f"mean_r_eff={row['mean_r_eff']:.2f}  "
                      f"mean_fit={row['mean_fit_at_reff_pct']:5.2f}%  "
                      f"SV_trig={row['safety_valve_triggers']}  "
                      f"SE-r_eff r={corr_str}", flush=True)
            max_range = max(w["r_eff_range"] for w in s["window_stability"])
            print(f"  -> max per-window r_eff range across r0 = {max_range}", flush=True)


if __name__ == "__main__":
    main()
