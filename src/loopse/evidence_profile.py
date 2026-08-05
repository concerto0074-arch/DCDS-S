"""Baseline-preserving loop evidence profile utilities."""

import numpy as np
import pandas as pd


def build_tad_index(tads, n):
    idx = np.full(n, -1, dtype=int)
    starts, ends = [], []
    for k, tad in enumerate(tads or []):
        s, e = int(tad[0]), int(tad[1])
        s = max(0, min(n, s))
        e = max(s + 1, min(n, e))
        idx[s:e] = k
        starts.append(s)
        ends.append(e)
    return idx, np.asarray(starts, dtype=int), np.asarray(ends, dtype=int)


def local_context_values(matrix, i, j, w=9, hollow=2):
    n = matrix.shape[0]
    r0, r1 = max(0, i - w), min(n, i + w + 1)
    c0, c1 = max(0, j - w), min(n, j + w + 1)
    patch = matrix[r0:r1, c0:c1].astype(float)
    if patch.size == 0:
        return np.asarray([0.0])
    rr = np.arange(r0, r1)[:, None]
    cc = np.arange(c0, c1)[None, :]
    mask = np.maximum(np.abs(rr - i), np.abs(cc - j)) > hollow
    vals = patch[mask]
    vals = vals[np.isfinite(vals)]
    return vals if len(vals) else np.asarray([0.0])


def norm01(series):
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    lo, hi = float(s.quantile(0.05)), float(s.quantile(0.95))
    if hi <= lo:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return ((s - lo) / (hi - lo)).clip(0.0, 1.0)


def add_evidence_profile(loops_df, raw_matrix, fusion_matrix, tads):
    """Add evidence-profile columns without changing loop rows, coordinates, or order."""
    if loops_df is None or len(loops_df) == 0:
        return loops_df.copy() if loops_df is not None else loops_df

    out = loops_df.reset_index(drop=True).copy()
    n = raw_matrix.shape[0]
    tad_idx, starts, ends = build_tad_index(tads, n)
    boundaries = np.unique(np.concatenate([starts, ends])) if len(starts) else np.array([0, n])
    diag_means = {}
    rows = []

    for _, row in out.iterrows():
        i, j = int(row["bin_i"]), int(row["bin_j"])
        i = max(0, min(n - 1, i))
        j = max(0, min(n - 1, j))
        d = abs(j - i)
        if d not in diag_means:
            diag = np.diagonal(raw_matrix, offset=d)
            diag_means[d] = float(np.mean(diag)) if len(diag) else 0.01

        ti = int(tad_idx[i]) if 0 <= i < n else -1
        tj = int(tad_idx[j]) if 0 <= j < n else -1
        min_bd = float(min(np.min(np.abs(boundaries - i)), np.min(np.abs(boundaries - j)))) if len(boundaries) else 0.0
        raw_obs = float(raw_matrix[i, j])
        fus_obs = float(fusion_matrix[i, j])
        fus_vals = local_context_values(fusion_matrix, i, j)
        raw_vals = local_context_values(raw_matrix, i, j)
        q95 = float(np.quantile(fus_vals, 0.95)) if len(fus_vals) else 0.0
        q90 = float(np.quantile(fus_vals, 0.90)) if len(fus_vals) else 0.0
        raw_q95 = float(np.quantile(raw_vals, 0.95)) if len(raw_vals) else 0.0
        rows.append({
            "ctx_same_tad": int(ti >= 0 and ti == tj),
            "ctx_tad_gap": int(abs(tj - ti)) if ti >= 0 and tj >= 0 else -1,
            "ctx_min_boundary_dist": min_bd,
            "ctx_boundary_score": 1.0 / (1.0 + min_bd),
            "ctx_distance_diag_ratio": raw_obs / max(diag_means[d], 0.01),
            "ctx_candidate_q95_ratio": fus_obs / max(q95, 1e-6),
            "ctx_candidate_q90_ratio": fus_obs / max(q90, 1e-6),
            "ctx_raw_local_q95_ratio": raw_obs / max(raw_q95, 1e-6),
            "ctx_raw_fusion_ratio": raw_obs / max(fus_obs, 1e-6),
        })

    extra = pd.DataFrame(rows)
    extra = extra[[c for c in extra.columns if c not in out.columns]]
    out = pd.concat([out, extra], axis=1)
    out["evidence_original_order"] = np.arange(len(out), dtype=int)
    out["evidence_core"] = (
        0.30 * norm01(out["score"])
        + 0.25 * norm01(out["apa_ratio"])
        + 0.25 * norm01(out["donut_ratio"])
        + 0.20 * norm01(out["od_ratio"])
    )
    out["evidence_context"] = (
        0.25 * norm01(out["ctx_distance_diag_ratio"])
        + 0.20 * norm01(out["ctx_candidate_q95_ratio"])
        + 0.15 * norm01(out["ctx_candidate_q90_ratio"])
        + 0.15 * norm01(out["ctx_boundary_score"])
        + 0.10 * out["ctx_same_tad"].astype(float)
        + 0.15 * norm01(1.0 / (1.0 + out["ctx_raw_fusion_ratio"]))  # raw/fusion 一致性维度
    )
    out["evidence_score"] = (0.75 * out["evidence_core"] + 0.25 * out["evidence_context"]).clip(0.0, 1.0)
    q33 = float(out["evidence_score"].quantile(0.33))
    q66 = float(out["evidence_score"].quantile(0.66))
    out["evidence_tier"] = np.where(
        out["evidence_score"] >= q66,
        "high",
        np.where(out["evidence_score"] >= q33, "medium", "low"),
    )
    profiles = []
    for _, row in out.iterrows():
        tags = []
        if row["evidence_core"] >= q66:
            tags.append("strong_core")
        if row["evidence_context"] >= q66:
            tags.append("strong_context")
        if int(row["ctx_same_tad"]) == 1:
            tags.append("same_tad")
        if float(row["ctx_min_boundary_dist"]) <= 5:
            tags.append("near_boundary")
        if not tags:
            tags.append("baseline_supported")
        profiles.append(";".join(tags))
    out["evidence_profile"] = profiles
    out["evidence_rank"] = out["evidence_score"].rank(method="first", ascending=False).astype(int)
    return out.reset_index(drop=True)
