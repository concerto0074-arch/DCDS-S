"""
DataProcessor — Hi-C 数据预处理引擎

核心功能:
1. ICE 均衡化 (不强制依赖 cooler 内置平衡权重)
2. 矩阵归一化
3. 下采样
4. 距离衰减修正
5. NaN / Inf 处理
"""

import numpy as np
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger("loopse")


class DataProcessor:
    """Hi-C 数据预处理器"""

    def __init__(self, normalize: bool = False, downsample_rate: float = 0.0):
        self.normalize = normalize
        self.downsample_rate = downsample_rate

    def process(self, matrix: np.ndarray) -> np.ndarray:
        """
        完整预处理管线

        1. 对称化
        2. NaN/Inf 处理
        3. 下采样 (可选)
        4. ICE 均衡化 (可选)
        5. 非负约束
        """
        m = matrix.copy().astype(np.float64)

        # Step 1: 对称化
        m = (m + m.T) / 2.0

        # Step 2: NaN/Inf 处理
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)

        # Step 3: 下采样
        if self.downsample_rate > 0 and self.downsample_rate < 1.0:
            rng = np.random.default_rng(42)
            mask = rng.random(m.shape) < self.downsample_rate
            m = m * mask.astype(np.float64)

        # Step 4: ICE 均衡化
        if self.normalize:
            m = self._ice_normalize(m)

        # Step 5: 非负约束
        m = np.maximum(m, 0)

        return m

    @staticmethod
    def _ice_normalize(matrix: np.ndarray, max_iter: int = 100,
                       tol: float = 1e-5) -> np.ndarray:
        """
        ICE (Iterative Correction and Eigenvector decomposition) 均衡化

        不强制依赖 cooler 的内置平衡权重
        自行实现 ICE 算法

        算法:
        1. 初始化 bias vector = 1
        2. 迭代: bias = row_sums / mean(row_sums)
        3. 归一化: M_ij = M_ij / (bias_i * bias_j)
        4. 收敛判断
        """
        m = matrix.copy()
        n = m.shape[0]

        bias = np.ones(n, dtype=np.float64)

        for iteration in range(max_iter):
            row_sums = m.sum(axis=1)
            mean_sum = row_sums.mean()

            if mean_sum == 0:
                break

            new_bias = row_sums / mean_sum
            new_bias = np.where(new_bias > 0, new_bias, 1.0)

            # 检查收敛
            delta = np.abs(new_bias - bias).max()
            bias = new_bias

            if delta < tol:
                logger.info(f"ICE converged at iteration {iteration}")
                break

            # 归一化
            for i in range(n):
                for j in range(n):
                    if bias[i] > 0 and bias[j] > 0:
                        m[i, j] /= (bias[i] * bias[j])

            # 对称化
            m = (m + m.T) / 2.0

        return m

    @staticmethod
    def compute_distance_decay(matrix: np.ndarray) -> np.ndarray:
        """计算距离衰减曲线"""
        n = matrix.shape[0]
        decay = np.zeros(n, dtype=np.float64)

        for d in range(n):
            diag = np.diagonal(matrix, offset=d)
            if len(diag) > 0:
                decay[d] = diag.mean()

        return decay

    @staticmethod
    def normalize_by_distance(matrix: np.ndarray) -> np.ndarray:
        """距离衰减归一化"""
        n = matrix.shape[0]
        decay = DataProcessor.compute_distance_decay(matrix)
        result = np.zeros_like(matrix, dtype=np.float64)

        for i in range(n):
            for j in range(n):
                d = abs(i - j)
                if d < n and decay[d] > 0:
                    result[i, j] = matrix[i, j] / decay[d]

        return result
