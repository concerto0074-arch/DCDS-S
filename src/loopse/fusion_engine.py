"""
FusionEngine — 三信号融合引擎

核心功能:
1. 张量重建信号 (M_tensor) + 流形降噪信号 (M_manifold) + 结构熵权重 (W_entropy)
2. 信息论自适应加权 — 基于局部 Shannon 熵
3. TAD mask 约束融合
4. 融合公式说明

融合公式:
  M_fused = TAD_mask × [α(M_tensor) × M_tensor + α(M_manifold) × M_manifold]
  其中 α(M) = 1 - H_local(M) / H_max
  H_local = 局部 Shannon 熵, H_max = log(k) (k=窗口内非零bin数)
"""

import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger("loopse")


@dataclass
class FusionConfig:
    """融合引擎配置"""
    window_size: int = 5       # 局部熵计算窗口
    min_weight: float = 0.1    # 最小权重下限
    tensor_boost: float = 1.0  # 张量信号增强系数
    manifold_boost: float = 1.0  # 流形信号增强系数


class FusionEngine:
    """
    三信号融合引擎: 基于信息论的自适应加权融合

    解决的问题:
    - 单一信号源(Tensor/Manifold)各有盲区
    - 固定权重无法适应局部信号质量差异
    - TAD 边界处信号需要约束

    方案:
    - 局部 Shannon 熵自适应评估信号质量
    - 低熵(高结构化)信号获得更高权重
    - TAD mask 约束跨 TAD 融合
    """

    def __init__(self, config: Optional[FusionConfig] = None):
        self.config = config or FusionConfig()

    def run(self, m_tensor: np.ndarray, m_manifold: np.ndarray,
            entropy_weight: np.ndarray,
            tad_mask: Optional[np.ndarray] = None) -> Dict:
        """
        运行融合管线

        Parameters
        ----------
        m_tensor : np.ndarray
            张量重建矩阵 (N×N)
        m_manifold : np.ndarray
            流形降噪矩阵 (N×N)
        entropy_weight : np.ndarray
            结构熵权重矩阵 (N×N)
        tad_mask : np.ndarray, optional
            TAD mask 矩阵 (N×N)

        Returns
        -------
        dict with keys: fused_matrix, alpha_tensor, alpha_manifold
        """
        n = m_tensor.shape[0]
        logger.info(f"FusionEngine: fusing {n}x{n} matrices")

        # Step 1: 计算局部 Shannon 熵 → 自适应权重
        alpha_tensor = self._compute_adaptive_weight(m_tensor)
        alpha_manifold = self._compute_adaptive_weight(m_manifold)

        # Step 2: 归一化权重 (确保 α_tensor + α_manifold ≈ 1)
        total_alpha = alpha_tensor + alpha_manifold
        total_alpha = np.where(total_alpha > 0, total_alpha, 1.0)
        alpha_tensor = alpha_tensor / total_alpha
        alpha_manifold = alpha_manifold / total_alpha

        # Step 3: 应用最小权重下限
        alpha_tensor = np.maximum(alpha_tensor, self.config.min_weight)
        alpha_manifold = np.maximum(alpha_manifold, self.config.min_weight)

        # 重新归一化
        total_alpha = alpha_tensor + alpha_manifold
        alpha_tensor = alpha_tensor / total_alpha
        alpha_manifold = alpha_manifold / total_alpha

        # Step 4: 熵权重调制
        alpha_tensor *= entropy_weight
        alpha_manifold *= entropy_weight

        # 重新归一化 (熵权重调制后)
        total_alpha = alpha_tensor + alpha_manifold
        total_alpha = np.where(total_alpha > 0, total_alpha, 1.0)
        alpha_tensor = alpha_tensor / total_alpha
        alpha_manifold = alpha_manifold / total_alpha

        # Step 5: 加权融合
        fused_matrix = (self.config.tensor_boost * alpha_tensor * m_tensor +
                        self.config.manifold_boost * alpha_manifold * m_manifold)

        # Step 6: TAD mask 约束
        if tad_mask is not None:
            fused_matrix *= tad_mask

        # Step 7: 对称化 + 非负
        fused_matrix = (fused_matrix + fused_matrix.T) / 2.0
        fused_matrix = np.maximum(fused_matrix, 0)

        logger.info(f"Fusion complete: mean={fused_matrix.mean():.4f}, "
                     f"max={fused_matrix.max():.4f}")

        return {
            "fused_matrix": fused_matrix,
            "alpha_tensor": alpha_tensor,
            "alpha_manifold": alpha_manifold,
        }

    def _compute_adaptive_weight(self, matrix: np.ndarray) -> np.ndarray:
        """
        计算自适应权重: 基于局部 Shannon 熵

        α(M) = 1 - H_local(M) / H_max

        低熵 = 高结构化 = 高权重
        高熵 = 低结构化 = 低权重

        向量化 — 用 scipy uniform_filter 近似局部熵。
        """
        n = matrix.shape[0]
        w = self.config.window_size

        # 局部非零计数 (用于 H_max = log(k))
        nonzero_mask = (matrix > 0).astype(np.float64)
        from scipy.ndimage import uniform_filter
        k_local = uniform_filter(nonzero_mask, size=2 * w + 1, mode='constant') * (2 * w + 1) ** 2
        k_local = np.maximum(k_local, 1.0)
        h_max = np.log(k_local)

        # 局部 Shannon 熵近似:
        # H = -Σ p_i log(p_i) ≈ log(Σ v) - Σ(v*log(v))/Σ(v)
        # 使用 uniform_filter 做局部求和
        log_matrix = np.where(matrix > 0, matrix * np.log(np.maximum(matrix, 1e-300)), 0.0)
        sum_v = uniform_filter(matrix, size=2 * w + 1, mode='constant')
        sum_vlogv = uniform_filter(log_matrix, size=2 * w + 1, mode='constant')

        # H_local ≈ log(sum_v) - sum_vlogv / sum_v  (近似)
        safe_sum = np.maximum(sum_v, 1e-300)
        h_local = np.log(safe_sum) - sum_vlogv / safe_sum
        h_local = np.maximum(h_local, 0.0)

        # α = 1 - H_local / H_max
        safe_h_max = np.maximum(h_max, 1e-300)
        weight = np.where(h_max > 0, 1.0 - h_local / safe_h_max, 1.0)
        weight = np.clip(weight, 0.0, 1.0)

        return weight

    @staticmethod
    def _local_shannon_entropy(window: np.ndarray) -> tuple:
        """
        计算局部 Shannon 熵

        H = -Σ p_i log(p_i)
        p_i = v_i / Σ v_j (归一化到概率分布)

        Returns
        -------
        (H_local, H_max)
        """
        values = window.flatten()
        nonzero = values[values > 0]

        if len(nonzero) == 0:
            return 0.0, 0.0

        total = nonzero.sum()
        if total == 0:
            return 0.0, 0.0

        probs = nonzero / total
        h_local = -np.sum(probs * np.log(probs))
        h_max = np.log(len(nonzero))

        return h_local, h_max
