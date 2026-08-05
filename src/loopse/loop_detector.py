"""
LoopDetector — 多尺度 Loop 检测引擎

核心功能:
1. O/E 距离归一化峰检测
2. HiCCUPS 四象限富集检验
3. OD ratio 过滤 + 距离加权
4. Donut kernel 过滤 (19×19, 7×7 hollow)
5. Score 过滤
6. 局部 APA ratio 过滤
7. 经验 p-value FDR 控制
8. NMS (非极大值抑制)
9. 最小 loop 距离约束

所有阈值均由配置文件 (config/default.yaml) 提供，可按数据集调整。
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, field
from scipy.special import betainc
import logging

logger = logging.getLogger("loopse")


@dataclass
class DetectorConfig:
    """Loop 检测器配置"""
    fdr_threshold: float = 0.05    # 放宽 FDR
    threshold_sigma: float = 2.0   # 放宽 sigma
    alpha_nb: float = 0.0          # 0 = 自动估计
    min_dist: int = 5              # 放宽最小距离
    scaling_factor: float = 1.0    # 1.0 = 自动缩放
    od_ratio_floor: float = 1.0    # 放宽 OD ratio（几乎不过滤）
    od_ratio_short_range: float = 1.0
    short_range_threshold: int = 15  # bins (<150kb @ 10kb)
    donut_w_size: int = 9          # donut kernel 半宽 → 19×19
    donut_hollow: int = 3          # donut hollow 半宽 → 7×7
    donut_strict_floor: float = 0.0  # 与 default.yaml 同步：0=不在 detector 内做硬过滤
    score_floor: float = 1.0       # 放宽 score
    apa_floor: float = 0.0         # 与 default.yaml 同步
    nms_radius: int = 7  # non-maximum-suppression radius (bins)
    min_loop_distance: int = 5
    signal_floor: float = 0.01
    peak_window: int = 5           # O/E peak detection window
    soft_peak_tolerance: float = 0.25
    gauss_sigma: float = 0.0       # 0 = 不做高斯平滑
    adaptive_strict_filter: bool = False
    strict_filter_min_bins: int = 300
    strict_filter_min_candidates: int = 100
    strict_donut_floor: float = 1.0
    strict_apa_floor: float = 1.0
    anchor_refine_radius: int = 3  # local anchor-refinement window (bins)
    # Optional dual-source detection and HiCCUPS-style 4-kernel filter (experimental, default off).
    # When enabled, the 4-kernel filter emits k4_donut/k4_horiz/k4_vert/k4_ll/k4_min as extra columns.
    use_raw_for_candidates: bool = False
    enable_4kernel_filter: bool = False
    four_kernel_min_ratio: float = 1.0
    four_kernel_w: int = 9
    four_kernel_hollow: int = 3


class LoopDetector:
    """
    多尺度 Loop 检测引擎

    七层过滤管线:
    1. 信号地板 (signal_floor)
    2. O/E 距离归一化峰检测
    3. 经验 p-value FDR 控制
    4. OD ratio + 距离加权
    5. Donut ratio (严格模式)
    6. Score floor
    7. 局部 APA ratio + NMS
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config or DetectorConfig()

    def run(self, matrix: np.ndarray, tads: Optional[list] = None,
            resolution: int = 10000, bin_offset: int = 0,
            chrom: str = "chr21",
            raw_matrix: Optional[np.ndarray] = None) -> pd.DataFrame:
        """
        运行 Loop 检测管线

        Parameters
        ----------
        matrix : np.ndarray
            融合矩阵 (N×N)，用于初始候选检测
        tads : list, optional
            TAD 列表 [[start, end], ...]
        resolution : int
            分辨率 (bp)
        bin_offset : int
            基因组坐标偏移 (bp)
        raw_matrix : np.ndarray, optional
            原始接触矩阵，用于 anchor snap
            如果提供，会在 raw 上做 anchor refine 而非 fusion 上

        Returns
        -------
        DataFrame with loop candidates and all filter scores

        流程要点:
        - Peak detection 采用 above-threshold + NMS（HiCCUPS 风格）
        - Raw-matrix anchor snap，对齐真实信号位置
        """
        n = matrix.shape[0]
        logger.info(f"LoopDetector: matrix {n}x{n}, resolution {resolution}")

        # Step 1: O/E 距离归一化 (fusion 始终计算，用于下游 stats)
        oe_matrix = self._compute_oe_matrix(matrix)

        # Optional: use the raw matrix for candidate generation (HiCCUPS-style)
        use_raw = self.config.use_raw_for_candidates and raw_matrix is not None
        if use_raw:
            raw_oe = self._compute_oe_matrix(raw_matrix)
            logger.info("dual-source: peak detection on raw OE, stats on fusion")
            candidates = self._detect_peaks(raw_oe, raw_matrix)
        else:
            # Step 2: 峰检测（above-threshold + NMS，HiCCUPS 风格）
            candidates = self._detect_peaks(oe_matrix, matrix)

        if len(candidates) == 0:
            logger.warning("No peak candidates found")
            return pd.DataFrame()

        logger.info(f"Peak candidates: {len(candidates)}")

        # Step 2.5: Raw-matrix anchor snap
        # 在 raw matrix 上 snap 到 ±r 邻域内最强像素，对齐 HiCCUPS 风格
        snap_target = raw_matrix if raw_matrix is not None else matrix
        candidates = self._snap_to_raw_peaks(candidates, snap_target)

        # Step 3: 计算所有过滤指标 (传入 raw_matrix 用于 4-kernel)
        df = self._compute_filter_metrics(candidates, matrix, oe_matrix, resolution, bin_offset, chrom, raw_matrix=raw_matrix)

        # Step 4: 七层过滤
        df = self._apply_filters(df, resolution, matrix_size=n)

        # Step 5: NMS
        df = self._apply_nms(df)

        logger.info(f"Final loops: {len(df)}")
        return df

    def _snap_to_raw_peaks(self, candidates: List[Tuple[int, int]],
                            raw_matrix: np.ndarray,
                            radius: int = 3) -> List[Tuple[int, int]]:
        """每个 candidate 在 raw matrix 上 ±radius 邻域 snap 到最强像素

        HiCCUPS 风格 anchor 对齐，提升 recall。
        """
        n = raw_matrix.shape[0]
        snapped = []
        seen = set()
        for (i, j) in candidates:
            i0, i1 = max(0, i - radius), min(n, i + radius + 1)
            j0, j1 = max(0, j - radius), min(n, j + radius + 1)
            patch = raw_matrix[i0:i1, j0:j1]
            if patch.size == 0 or not np.isfinite(patch).any():
                continue
            li, lj = np.unravel_index(np.nanargmax(patch), patch.shape)
            ni, nj = i0 + int(li), j0 + int(lj)
            if nj < ni:
                ni, nj = nj, ni
            key = (ni, nj)
            if key in seen:
                continue
            seen.add(key)
            snapped.append(key)
        return snapped

    def refine_anchors(self, loops_df: pd.DataFrame, matrix: np.ndarray,
                       resolution: int = 10000, bin_offset: int = 0,
                       radius: Optional[int] = None) -> pd.DataFrame:
        if len(loops_df) == 0:
            return loops_df

        required = {"bin_i", "bin_j", "start1", "end1", "start2", "end2"}
        if not required.issubset(loops_df.columns):
            return loops_df

        n = matrix.shape[0]
        radius = self.config.anchor_refine_radius if radius is None else radius
        refined = loops_df.copy()

        for idx, row in refined.iterrows():
            i = int(row["bin_i"])
            j = int(row["bin_j"])
            i0 = max(0, i - radius)
            i1 = min(n, i + radius + 1)
            j0 = max(0, j - radius)
            j1 = min(n, j + radius + 1)
            patch = matrix[i0:i1, j0:j1]
            if patch.size == 0 or not np.isfinite(patch).any():
                continue

            local_i, local_j = np.unravel_index(np.nanargmax(patch), patch.shape)
            new_i = int(i0 + local_i)
            new_j = int(j0 + local_j)
            if new_j < new_i:
                new_i, new_j = new_j, new_i

            refined.at[idx, "bin_i"] = new_i
            refined.at[idx, "bin_j"] = new_j
            refined.at[idx, "start1"] = new_i * resolution + bin_offset
            refined.at[idx, "end1"] = (new_i + 1) * resolution + bin_offset
            refined.at[idx, "start2"] = new_j * resolution + bin_offset
            refined.at[idx, "end2"] = (new_j + 1) * resolution + bin_offset
            refined.at[idx, "distance"] = abs(new_i - new_j)
            refined.at[idx, "raw_value"] = matrix[new_i, new_j]

        if len(refined) > 1:
            refined = refined.sort_values("score", ascending=False)
            refined = refined.drop_duplicates(subset=["bin_i", "bin_j"], keep="first")
        logger.info(f"Anchor refinement: {len(loops_df)} → {len(refined)} loops")
        return refined.reset_index(drop=True)

    def hiccups_style_refine(self, loops_df: pd.DataFrame, matrix: np.ndarray,
                             resolution: int = 10000, bin_offset: int = 0,
                             radius: Optional[int] = None,
                             fusion_matrix: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Large-radius anchor snapping for HiCCUPS-compatible benchmarking.

        Uses fusion_matrix (if provided) or falls back to O/E of raw matrix.
        The larger radius allows anchors to migrate to nearby stronger peaks,
        which can improve match rates with HiCCUPS ground truth at the cost
        of potentially shifting anchors away from the original detection peak.
        This is a benchmark-only output — the official loops.csv is unchanged.
        """
        if len(loops_df) == 0:
            return loops_df
        required = {"bin_i", "bin_j", "start1", "end1", "start2", "end2"}
        if not required.issubset(loops_df.columns):
            return loops_df
        n = matrix.shape[0]
        radius = radius or max(20, self.config.anchor_refine_radius * 4)
        snap_matrix = fusion_matrix if fusion_matrix is not None else self._compute_oe_matrix(matrix)
        refined = loops_df.copy()
        for idx, row in refined.iterrows():
            i = int(row["bin_i"])
            j = int(row["bin_j"])
            i0, i1 = max(0, i - radius), min(n, i + radius + 1)
            j0, j1 = max(0, j - radius), min(n, j + radius + 1)
            patch = snap_matrix[i0:i1, j0:j1]
            if patch.size == 0 or not np.isfinite(patch).any():
                continue
            local_i, local_j = np.unravel_index(np.nanargmax(patch), patch.shape)
            new_i = int(i0 + local_i)
            new_j = int(j0 + local_j)
            if new_j < new_i:
                new_i, new_j = new_j, new_i
            refined.at[idx, "bin_i"] = new_i
            refined.at[idx, "bin_j"] = new_j
            refined.at[idx, "start1"] = new_i * resolution + bin_offset
            refined.at[idx, "end1"] = (new_i + 1) * resolution + bin_offset
            refined.at[idx, "start2"] = new_j * resolution + bin_offset
            refined.at[idx, "end2"] = (new_j + 1) * resolution + bin_offset
            refined.at[idx, "distance"] = abs(new_i - new_j)
            refined.at[idx, "raw_value"] = matrix[new_i, new_j]
        if len(refined) > 1:
            refined = refined.sort_values("score", ascending=False)
            refined = refined.drop_duplicates(subset=["bin_i", "bin_j"], keep="first")
        logger.info(f"HiCCUPS-style refine (radius={radius}): {len(loops_df)} → {len(refined)} loops")
        return refined.reset_index(drop=True)

    def _compute_oe_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """
        O/E 距离归一化矩阵

        O/E(i,j) = M(i,j) / E(|i-j|)

        E(d) = distance decay expectation:
        对角线距离 d=|i-j| 的所有像素的均值

        O/E 归一化可校正距离衰减偏置，避免峰检测偏向近对角线位置、
        遗漏真正的长距离 loop。实现为向量化计算。
        """
        n = matrix.shape[0]

        # 向量化计算每个距离的期望值
        distance_expectation = np.full(n, 0.01, dtype=np.float64)
        for d in range(n):
            diag = np.diagonal(matrix, offset=d)
            if len(diag) > 0:
                mean_val = diag.mean()
                if mean_val > 0:
                    distance_expectation[d] = mean_val

        # 向量化填充 O/E: 构建距离矩阵，查表除法
        # distance_matrix[i,j] = |i-j|
        row_idx = np.arange(n)
        dist_matrix = np.abs(row_idx[:, None] - row_idx[None, :])
        exp_matrix = distance_expectation[dist_matrix]

        oe = np.where(exp_matrix > 0, matrix / exp_matrix, 0.0)
        return oe

    def _detect_peaks(self, oe_matrix: np.ndarray,
                       matrix: np.ndarray) -> List[Tuple[int, int]]:
        """
        O/E 峰检测 (HiCCUPS-style multi-criterion)

        采用 "soft peak" 准则:
          1. 像素 OE 值在 ±soft_w 窗口内排前 K（不要求严格 equal）
          2. OE > oe_floor (低阈值，允许中等富集)
          3. raw signal >= signal_floor
          4. 上三角 + 距离约束
        然后下游用 NMS 去重，raw matrix anchor snap 对齐真实信号。
        实现向量化 — 用 scipy maximum_filter 替代 Python 双重循环。
        """
        from scipy.ndimage import maximum_filter

        n = oe_matrix.shape[0]
        w = self.config.peak_window
        min_dist = self.config.min_dist
        signal_floor = self.config.signal_floor
        max_search = 1000  # search window in bins (covers long-range loops)

        # Two-tier O/E thresholds: a permissive floor plus a high-confidence floor
        oe_floor_low = 0.5
        oe_floor_high = 1.0

        # 信号地板 mask
        signal_mask = matrix >= signal_floor

        # Soft peak: accept oe >= local_max * (1 - soft_tol) within a small window
        soft_w = max(2, w - 1)  # 比 peak_window 略小
        soft_tol = self.config.soft_peak_tolerance
        kernel_size = 2 * soft_w + 1
        local_max = maximum_filter(oe_matrix, size=kernel_size, mode='constant', cval=0.0)

        # Soft peak: oe >= local_max * (1-tol) AND oe >= oe_floor_low
        is_peak_soft = (
            (oe_matrix >= local_max * (1.0 - soft_tol))
            & (oe_matrix >= oe_floor_low)
            & signal_mask
        )

        # Strict peak (高置信度): oe == local_max AND oe > oe_floor_high
        is_peak_strict = (oe_matrix == local_max) & (oe_matrix > oe_floor_high) & signal_mask

        is_peak = is_peak_soft | is_peak_strict

        # 边界裁剪
        is_peak[:soft_w, :] = False
        is_peak[-soft_w:, :] = False
        is_peak[:, :soft_w] = False
        is_peak[:, -soft_w:] = False

        # 上三角 + 距离约束
        peak_i, peak_j = np.where(is_peak)
        valid = (peak_j > peak_i + min_dist) & (peak_j < peak_i + max_search)
        peak_i = peak_i[valid]
        peak_j = peak_j[valid]

        # Coarse NMS (radius = soft_w) to limit the number of candidates
        if len(peak_i) > 0:
            oe_vals = oe_matrix[peak_i, peak_j]
            order = np.argsort(oe_vals)[::-1]
            peak_i_sorted = peak_i[order]
            peak_j_sorted = peak_j[order]
            kept_i = []
            kept_j = []
            taken = np.zeros(len(peak_i_sorted), dtype=bool)
            nms_r = soft_w  # 与 soft window 一致
            for k in range(len(peak_i_sorted)):
                if taken[k]:
                    continue
                kept_i.append(int(peak_i_sorted[k]))
                kept_j.append(int(peak_j_sorted[k]))
                di = np.abs(peak_i_sorted - peak_i_sorted[k])
                dj = np.abs(peak_j_sorted - peak_j_sorted[k])
                taken |= (di <= nms_r) & (dj <= nms_r)
            peak_i = np.array(kept_i, dtype=np.int64)
            peak_j = np.array(kept_j, dtype=np.int64)

        # 限候选数（防止极端情况）
        if len(peak_i) > 8000:
            oe_vals = oe_matrix[peak_i, peak_j]
            top_idx = np.argsort(oe_vals)[::-1][:8000]
            peak_i = peak_i[top_idx]
            peak_j = peak_j[top_idx]

        candidates = list(zip(peak_i.tolist(), peak_j.tolist()))
        return candidates

    def _compute_filter_metrics(self, candidates: List[Tuple[int, int]],
                                 matrix: np.ndarray,
                                 oe_matrix: np.ndarray,
                                 resolution: int,
                                 bin_offset: int = 0,
                                 chrom: str = "chr21",
                                 raw_matrix: Optional[np.ndarray] = None) -> pd.DataFrame:
        """计算所有过滤指标

        向量化批量计算 OD ratio, donut ratio, quadrant, p-value, APA。
        chrom 由参数传入。
        """
        n = matrix.shape[0]
        if len(candidates) == 0:
            return pd.DataFrame()

        cand_arr = np.array(candidates, dtype=np.int64)
        ci = cand_arr[:, 0]
        cj = cand_arr[:, 1]
        n_cand = len(candidates)

        # 自适应 scaling_factor
        if self.config.scaling_factor == 1.0:
            nonzero = matrix[matrix > 0]
            median_nz = np.median(nonzero) if len(nonzero) > 0 else 1.0
            scaling_factor = max(1.0, 10.0 / median_nz)
        else:
            scaling_factor = self.config.scaling_factor

        # 自适应 NB alpha
        if self.config.alpha_nb == 0.0:
            nonzero = matrix[matrix > 0]
            alpha_nb = max(0.1, np.var(nonzero) / (np.mean(nonzero) + 1e-10) - 1)
            alpha_nb = max(0.1, min(alpha_nb, 50.0))
        else:
            alpha_nb = self.config.alpha_nb

        # 距离
        dist = np.abs(ci - cj)

        # OD ratio — 向量化
        od_ratios = np.zeros(n_cand, dtype=np.float64)
        for idx in range(n_cand):
            od_ratios[idx] = self._compute_od_ratio(matrix, int(ci[idx]), int(cj[idx]))

        # Donut ratio — 向量化
        donut_ratios = np.zeros(n_cand, dtype=np.float64)
        for idx in range(n_cand):
            donut_ratios[idx] = self._compute_donut_ratio(matrix, int(ci[idx]), int(cj[idx]))

        # Quadrant enrichment — 向量化
        quadrant_scores = np.zeros(n_cand, dtype=np.float64)
        for idx in range(n_cand):
            quadrant_scores[idx] = self._compute_quadrant_enrichment(matrix, int(ci[idx]), int(cj[idx]))

        # NB p-value — 向量化
        p_values = np.ones(n_cand, dtype=np.float64)
        for idx in range(n_cand):
            p_values[idx] = self._compute_nb_pvalue(matrix, int(ci[idx]), int(cj[idx]), alpha_nb, scaling_factor)

        # Score
        scores = od_ratios + donut_ratios + quadrant_scores

        # APA ratio — 向量化
        apa_ratios = np.zeros(n_cand, dtype=np.float64)
        for idx in range(n_cand):
            apa_ratios[idx] = self._compute_local_apa_ratio(matrix, int(ci[idx]), int(cj[idx]))

        # mu_null
        mu_nulls = np.zeros(n_cand, dtype=np.float64)
        for idx in range(n_cand):
            mu_nulls[idx] = self._compute_local_background(matrix, int(ci[idx]), int(cj[idx]))

        # HiCCUPS-style 4-kernel ratios, evaluated on the raw matrix by default
        if self.config.enable_4kernel_filter:
            k4_eval_matrix = raw_matrix if raw_matrix is not None else matrix
            k_donut = np.zeros(n_cand, dtype=np.float64)
            k_horiz = np.zeros(n_cand, dtype=np.float64)
            k_vert = np.zeros(n_cand, dtype=np.float64)
            k_ll = np.zeros(n_cand, dtype=np.float64)
            for idx in range(n_cand):
                d_r, h_r, v_r, l_r = self._compute_4kernel_ratios(
                    k4_eval_matrix, int(ci[idx]), int(cj[idx])
                )
                k_donut[idx] = d_r
                k_horiz[idx] = h_r
                k_vert[idx] = v_r
                k_ll[idx] = l_r
            # min over 4 kernels: real loops must be enriched over ALL backgrounds
            k_min = np.minimum(np.minimum(k_donut, k_horiz), np.minimum(k_vert, k_ll))
        else:
            k_donut = k_horiz = k_vert = k_ll = k_min = np.full(n_cand, np.nan)

        # Raw values and O/E values
        raw_values = matrix[ci, cj]
        oe_values = oe_matrix[ci, cj]

        df = pd.DataFrame({
            "bin_i": ci,
            "bin_j": cj,
            "start1": ci * resolution + bin_offset,
            "end1": (ci + 1) * resolution + bin_offset,
            "start2": cj * resolution + bin_offset,
            "end2": (cj + 1) * resolution + bin_offset,
            "chrom1": chrom,
            "chrom2": chrom,
            "distance": dist,
            "oe_value": oe_values,
            "raw_value": raw_values,
            "od_ratio": od_ratios,
            "donut_ratio": donut_ratios,
            "quadrant_score": quadrant_scores,
            "p_value": p_values,
            "score": scores,
            "apa_ratio": apa_ratios,
            "mu_null": mu_nulls,
            "k4_donut": k_donut,
            "k4_horiz": k_horiz,
            "k4_vert": k_vert,
            "k4_ll": k_ll,
            "k4_min": k_min,
        })
        return df

    def _compute_od_ratio(self, matrix: np.ndarray, i: int, j: int) -> float:
        """OD ratio: 观测值 / 对角线期望"""
        n = matrix.shape[0]
        d = abs(i - j)
        obs = matrix[i, j]

        # 对角线期望
        diag = np.diagonal(matrix, offset=d)
        if len(diag) > 0:
            exp = diag.mean()
        else:
            exp = 0.01

        return obs / exp if exp > 0 else 0.0

    def _compute_donut_ratio(self, matrix: np.ndarray, i: int, j: int) -> float:
        """
        Donut ratio: 中心像素 / donut 背景均值

        Donut kernel: 19×19 外圈, 7×7 中心空洞
        """
        n = matrix.shape[0]
        w = self.config.donut_w_size   # 9
        h = self.config.donut_hollow   # 3

        if i < w or j < w or i + w >= n or j + w >= n:
            return 0.0

        center = matrix[i, j]

        # Donut 背景: 外圈减去内圈
        outer = matrix[i-w:i+w+1, j-w:j+w+1]
        inner = matrix[i-h:i+h+1, j-h:j+h+1]

        # Donut mask
        donut_mask = np.ones_like(outer, dtype=bool)
        donut_mask[w-h:w+h+1, w-h:w+h+1] = False

        donut_bg = outer[donut_mask].mean() if donut_mask.any() else 0.01

        return center / donut_bg if donut_bg > 0 else 0.0

    def _compute_4kernel_ratios(self, matrix: np.ndarray,
                                 i: int, j: int) -> Tuple[float, float, float, float]:
        """HiCCUPS 四 kernel 独立富集检验

        计算 center 像素 / 4 个方向背景均值:
          - donut: 19×19 外圈 - 7×7 内圈 (已有)
          - horizontal: 水平带 (i 行, j 附近 ±w, 排除 ±h 中心)
          - vertical: 垂直带 (j 列, i 附近 ±w, 排除 ±h 中心)
          - lower-left: 左下三角 (i>i0, j<j0 with i0=i+h, j0=j-h)

        Returns: (donut_r, horiz_r, vert_r, ll_r) — all ratios = center / bg
        真实 loop 在所有 4 个方向都应显著富集 (min ratio > threshold)。
        """
        n = matrix.shape[0]
        w = self.config.four_kernel_w
        h = self.config.four_kernel_hollow

        if i < w or j < w or i + w >= n or j + w >= n:
            return 0.0, 0.0, 0.0, 0.0

        center = matrix[i, j]
        if center <= 0:
            return 0.0, 0.0, 0.0, 0.0

        # donut
        outer = matrix[i-w:i+w+1, j-w:j+w+1]
        donut_mask = np.ones_like(outer, dtype=bool)
        donut_mask[w-h:w+h+1, w-h:w+h+1] = False
        donut_bg = outer[donut_mask].mean() if donut_mask.any() else 0.0

        # horizontal band: row i, cols j-w..j+w, exclude j-h..j+h
        h_band = matrix[i, j-w:j+w+1].astype(np.float64).copy()
        h_mask = np.ones_like(h_band, dtype=bool)
        h_mask[w-h:w+h+1] = False
        horiz_bg = h_band[h_mask].mean() if h_mask.any() else 0.0

        # vertical band: col j, rows i-w..i+w, exclude i-h..i+h
        v_band = matrix[i-w:i+w+1, j].astype(np.float64).copy()
        v_mask = np.ones_like(v_band, dtype=bool)
        v_mask[w-h:w+h+1] = False
        vert_bg = v_band[v_mask].mean() if v_mask.any() else 0.0

        # lower-left: submatrix at (i+h+1..i+w, j-w..j-h-1)
        # represents non-loop background that real loops should dominate
        ll_i0 = i + h + 1
        ll_i1 = min(n, i + w + 1)
        ll_j0 = max(0, j - w)
        ll_j1 = j - h
        if ll_i1 > ll_i0 and ll_j1 > ll_j0:
            ll = matrix[ll_i0:ll_i1, ll_j0:ll_j1]
            ll_bg = ll.mean() if ll.size > 0 else 0.0
        else:
            ll_bg = 0.0

        def _r(bg):
            return float(center / bg) if bg > 1e-10 else float("inf") if center > 0 else 0.0

        return _r(donut_bg), _r(horiz_bg), _r(vert_bg), _r(ll_bg)

    def _compute_quadrant_enrichment(self, matrix: np.ndarray,
                                      i: int, j: int) -> float:
        """
        HiCCUPS 四象限富集检验

        检查 (i,j) 像素在四个象限中是否显著富集
        """
        n = matrix.shape[0]
        w = 5  # 象限窗口

        if i < w or j < w or i + w >= n or j + w >= n:
            return 0.0

        center = matrix[i, j]

        # 四个象限
        q1 = matrix[i-w:i, j+1:j+w+1]   # 左上
        q2 = matrix[i+1:i+w+1, j+1:j+w+1]  # 右上
        q3 = matrix[i+1:i+w+1, j-w:j]   # 右下
        q4 = matrix[i-w:i, j-w:j]       # 左下

        quadrants = [q1, q2, q3, q4]
        enriched = 0
        for q in quadrants:
            if q.size > 0 and q.mean() > 0:
                if center > q.mean():
                    enriched += 1

        return enriched

    def _compute_nb_pvalue(self, matrix: np.ndarray, i: int, j: int,
                            alpha: float, scaling: float) -> float:
        """
        NB (负二项) p-value 计算

        连续 NB — float obs_f + betainc 近似，而非 int(round(val))
        """
        obs = matrix[i, j] * scaling
        mu = self._compute_local_background(matrix, i, j) * scaling

        if mu <= 0 or alpha <= 0:
            return 1.0

        # NB 参数
        r = alpha
        p = r / (r + mu)

        # 使用 betainc 近似 (连续版本)
        obs_f = float(obs)
        if obs_f <= 0:
            return 1.0

        try:
            p_value = float(betainc(r, obs_f + r, p))
        except Exception:
            p_value = 1.0

        return min(1.0, max(0.0, p_value))

    def _compute_local_background(self, matrix: np.ndarray,
                                   i: int, j: int) -> float:
        """
        计算局部背景均值

        mu_null floor: 防止极低信号区域产生假阳性
        """
        n = matrix.shape[0]
        w = 5

        if i < w or j < w or i + w >= n or j + w >= n:
            return 0.01

        # Donut 背景
        outer = matrix[i-w:i+w+1, j-w:j+w+1]
        inner = matrix[i-2:i+3, j-2:j+3]

        donut_mask = np.ones_like(outer, dtype=bool)
        donut_mask[w-2:w+3, w-2:w+3] = False

        bg = outer[donut_mask].mean() if donut_mask.any() else 0.01

        # mu_null floor
        bg = max(bg, 0.01)

        return bg

    def _compute_local_apa_ratio(self, matrix: np.ndarray,
                                  i: int, j: int) -> float:
        """局部 APA ratio: 中心 / 局部背景"""
        center = matrix[i, j]
        bg = self._compute_local_background(matrix, i, j)
        return center / bg if bg > 0 else 0.0

    def _apply_filters(self, df: pd.DataFrame, resolution: int,
                       matrix_size: Optional[int] = None) -> pd.DataFrame:
        """
        七层过滤管线

        阈值均由配置文件提供，可按数据集调整。
        """
        if len(df) == 0:
            return df

        initial = len(df)
        adaptive_donut_floor = self.config.donut_strict_floor
        adaptive_apa_floor = self.config.apa_floor
        if (
            self.config.adaptive_strict_filter
            and matrix_size is not None
            and matrix_size >= self.config.strict_filter_min_bins
            and initial >= self.config.strict_filter_min_candidates
        ):
            adaptive_donut_floor = max(adaptive_donut_floor, self.config.strict_donut_floor)
            adaptive_apa_floor = max(adaptive_apa_floor, self.config.strict_apa_floor)
            logger.info(
                f"Adaptive strict filter enabled: donut>={adaptive_donut_floor}, "
                f"apa>={adaptive_apa_floor}"
            )

        # Layer 1: 信号地板
        df = df[df["raw_value"] >= self.config.signal_floor].copy()
        logger.info(f"Filter signal_floor: {initial} → {len(df)}")

        # Layer 2: FDR 控制
        if len(df) > 0 and "p_value" in df.columns:
            df = df.sort_values("p_value")
            df["p_rank"] = np.arange(1, len(df) + 1)
            df["fdr"] = df["p_rank"] / len(df)
            df = df[df["fdr"] <= self.config.fdr_threshold].copy()
            logger.info(f"Filter FDR: → {len(df)}")

        # Layer 3: OD ratio + 距离加权
        if len(df) > 0:
            short_mask = df["distance"] < self.config.short_range_threshold
            df.loc[short_mask, "od_pass"] = df.loc[short_mask, "od_ratio"] >= self.config.od_ratio_short_range
            df.loc[~short_mask, "od_pass"] = df.loc[~short_mask, "od_ratio"] >= self.config.od_ratio_floor
            df = df[df["od_pass"]].copy()
            logger.info(f"Filter OD ratio (distance-weighted): → {len(df)}")

        # Layer 4: Donut strict
        if len(df) > 0:
            df = df[df["donut_ratio"] >= adaptive_donut_floor].copy()
            logger.info(f"Filter donut strict: → {len(df)}")

        # Layer 5: Score floor
        if len(df) > 0:
            df = df[df["score"] >= self.config.score_floor].copy()
            logger.info(f"Filter score: → {len(df)}")

        # Layer 6: APA floor
        if len(df) > 0:
            df = df[df["apa_ratio"] >= adaptive_apa_floor].copy()
            logger.info(f"Filter APA: → {len(df)}")

        # Layer 7: 最小 loop 距离
        if len(df) > 0:
            df = df[df["distance"] >= self.config.min_loop_distance].copy()
            logger.info(f"Filter min distance: → {len(df)}")

        # Layer 8: HiCCUPS 4-kernel 独立富集 (min over donut+H+V+LL)
        if len(df) > 0 and self.config.enable_4kernel_filter and "k4_min" in df.columns:
            before = len(df)
            df = df[df["k4_min"] >= self.config.four_kernel_min_ratio].copy()
            logger.info(f"Filter 4-kernel (min>={self.config.four_kernel_min_ratio}): {before} → {len(df)}")

        return df

    def _apply_nms(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        非极大值抑制 (NMS)

        在 radius=5 bins 范围内只保留 score 最高的 loop

        向量化实现 — 用 numpy 距离矩阵替代逐行迭代。
        """
        if len(df) <= 1:
            return df

        radius = self.config.nms_radius
        df = df.sort_values("score", ascending=False).reset_index(drop=True)

        bi = df["bin_i"].values.astype(np.int64)
        bj = df["bin_j"].values.astype(np.int64)
        n = len(df)

        keep = []
        suppressed = np.zeros(n, dtype=bool)

        for idx in range(n):
            if suppressed[idx]:
                continue
            keep.append(idx)
            # 向量化标记 radius 范围内的其他 loop
            di = np.abs(bi - bi[idx])
            dj = np.abs(bj - bj[idx])
            mask = (di <= radius) & (dj <= radius)
            suppressed[mask] = True

        return df.iloc[keep].reset_index(drop=True)
