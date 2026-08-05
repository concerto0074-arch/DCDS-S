"""
APA (Aggregate Peak Analysis) — 聚合峰值分析

核心功能:
1. P2LL (Peak-to-Local-Local ratio) 计算
2. Z-score 计算
3. APA 矩阵生成

评估检测到的 loop 信号在局部背景上的富集程度
"""

import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger("loopse")


def compute_apa(loops, matrix: np.ndarray,
                resolution: int = 10000,
                window: int = 10,
                bin_offset: int = 0) -> Dict:
    """
    计算 APA 指标

    Parameters
    ----------
    loops : DataFrame or list of (i, j) tuples
        Loop 检测结果. DataFrame 需包含 start1, start2 列;
        list 为 (bin_i, bin_j) 坐标对
    matrix : np.ndarray
        融合矩阵
    resolution : int
        分辨率 (bp)
    window : int
        APA 窗口半径 (bins)

    Returns
    -------
    dict with keys: apa_matrix, p2ll, z_score
    """
    n = matrix.shape[0]

    if len(loops) == 0:
        logger.warning("No loops provided for APA analysis")
        return {"apa_matrix": np.zeros((2*window+1, 2*window+1)),
                "p2ll": 0.0, "z_score": 0.0}

    apa_size = 2 * window + 1
    apa_matrix = np.zeros((apa_size, apa_size), dtype=np.float64)
    count = 0

    # Support both DataFrame and list-of-tuples input
    if hasattr(loops, 'iterrows'):
        # DataFrame input
        for _, row in loops.iterrows():
            if "start1" not in row or "start2" not in row:
                continue
            i = int((row["start1"] - bin_offset) // resolution)
            j = int((row["start2"] - bin_offset) // resolution)

            if i < window or j < window or i + window >= n or j + window >= n:
                continue

            patch = matrix[i-window:i+window+1, j-window:j+window+1]
            apa_matrix += patch
            count += 1
    else:
        # list-of-tuples input: (bin_i, bin_j)
        for item in loops:
            if isinstance(item, (list, tuple)):
                i, j = int(item[0]), int(item[1])
            else:
                continue

            if i < window or j < window or i + window >= n or j + window >= n:
                continue

            patch = matrix[i-window:i+window+1, j-window:j+window+1]
            apa_matrix += patch
            count += 1

    if count > 0:
        apa_matrix /= count

    # P2LL: 中心像素 / 局部背景均值
    center = apa_matrix[window, window]
    # Donut 背景 (排除中心 3×3)
    donut_mask = np.ones_like(apa_matrix, dtype=bool)
    donut_mask[window-1:window+2, window-1:window+2] = False
    local_bg = apa_matrix[donut_mask].mean() if donut_mask.any() else 1.0

    p2ll = center / local_bg if local_bg > 0 else 0.0

    # Z-score
    bg_std = apa_matrix[donut_mask].std() if donut_mask.any() else 1.0
    z_score = (center - local_bg) / bg_std if bg_std > 0 else 0.0

    logger.info(f"APA: P2LL={p2ll:.2f}, Z-score={z_score:.2f}, n_loops={count}")

    return {
        "apa_matrix": apa_matrix,
        "p2ll": p2ll,
        "z_score": z_score,
    }
