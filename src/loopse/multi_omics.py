"""
MultiOmicsValidator — 多组学验证引擎

核心功能:
1. CTCF ChIP-seq 信号验证
2. ATAC-seq 开放染色质验证
3. RNA-seq 基因表达验证
4. 置信度综合评分
5. 优雅降级 — 无组学数据时不崩溃

注意: RNA-seq interval logic is coarse (covers entire region between anchors)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger("loopse")


@dataclass
class MultiOmicsConfig:
    """多组学验证配置"""
    ctcf_weight: float = 0.4
    atac_weight: float = 0.3
    rna_weight: float = 0.3
    confidence_threshold: float = 0.5


class MultiOmicsValidator:
    """
    多组学验证引擎: 利用外部组学数据验证 loop 的生物学真实性

    解决的问题:
    - 纯计算检测的 loop 缺乏生物学证据
    - FP 可能通过统计过滤但缺乏组学支持
    - 需要多维度交叉验证提高可信度

    方案:
    - CTCF: loop anchor 处应有 CTCF 结合信号
    - ATAC: loop anchor 处应为开放染色质
    - RNA: loop 连接的基因区域应有表达
    - 综合置信度: 加权平均
    """

    def __init__(self, config: Optional[MultiOmicsConfig] = None):
        self.config = config or MultiOmicsConfig()
        self._ctcf_signal = None
        self._atac_signal = None
        self._rna_signal = None

    def load_ctcf(self, signal: np.ndarray):
        """加载 CTCF ChIP-seq 信号"""
        self._ctcf_signal = signal
        logger.info(f"CTCF signal loaded: {len(signal)} bins")

    def load_atac(self, signal: np.ndarray):
        """加载 ATAC-seq 信号"""
        self._atac_signal = signal
        logger.info(f"ATAC signal loaded: {len(signal)} bins")

    def load_rna(self, signal: np.ndarray):
        """加载 RNA-seq 信号"""
        self._rna_signal = signal
        logger.info(f"RNA signal loaded: {len(signal)} bins")

    def validate(self, loops_df: pd.DataFrame,
                 chrom: str = "chr21") -> pd.DataFrame:
        """
        验证 loop 的组学支持

        Parameters
        ----------
        loops_df : DataFrame
            Loop 检测结果
        chrom : str
            染色体名称

        Returns
        -------
        DataFrame with added omics columns and confidence score
        """
        if len(loops_df) == 0:
            return loops_df

        df = loops_df.copy()

        # CTCF 验证
        if self._ctcf_signal is not None:
            df["ctcf_score"] = df.apply(
                lambda row: self._score_anchor(row, self._ctcf_signal), axis=1
            )
        else:
            df["ctcf_score"] = np.nan

        # ATAC 验证
        if self._atac_signal is not None:
            df["atac_score"] = df.apply(
                lambda row: self._score_anchor(row, self._atac_signal), axis=1
            )
        else:
            df["atac_score"] = np.nan

        # RNA 验证
        if self._rna_signal is not None:
            df["rna_score"] = df.apply(
                lambda row: self._score_interval(row, self._rna_signal), axis=1
            )
        else:
            df["rna_score"] = np.nan

        # 综合置信度
        df["confidence"] = self._compute_confidence(df)

        return df

    def _score_anchor(self, row, signal: np.ndarray) -> float:
        """评估单个 anchor 处的组学信号"""
        if "start1" not in row or "start2" not in row:
            return 0.0

        # 两个 anchor 的信号
        bin1 = int(row["start1"] // 10000) if "start1" in row else 0
        bin2 = int(row["start2"] // 10000) if "start2" in row else 0

        score1 = self._get_signal_at(signal, bin1)
        score2 = self._get_signal_at(signal, bin2)

        return (score1 + score2) / 2.0

    def _score_interval(self, row, signal: np.ndarray) -> float:
        """
        评估 loop 连接区域的组学信号

        注意: interval logic is coarse — covers entire region between anchors
        """
        if "start1" not in row or "start2" not in row:
            return 0.0

        bin1 = int(row["start1"] // 10000)
        bin2 = int(row["start2"] // 10000)

        start = min(bin1, bin2)
        end = max(bin1, bin2)

        if start >= len(signal) or end >= len(signal):
            return 0.0

        # 粗粒度: 覆盖两个 anchor 之间的整个区域
        region = signal[start:end + 1]
        return float(region.mean()) if len(region) > 0 else 0.0

    @staticmethod
    def _get_signal_at(signal: np.ndarray, bin_idx: int) -> float:
        """获取指定 bin 的信号值"""
        if bin_idx < 0 or bin_idx >= len(signal):
            return 0.0
        return float(signal[bin_idx])

    def _compute_confidence(self, df: pd.DataFrame) -> pd.Series:
        """计算综合置信度"""
        weights = {
            "ctcf_score": self.config.ctcf_weight,
            "atac_score": self.config.atac_weight,
            "rna_score": self.config.rna_weight,
        }

        confidence = pd.Series(0.0, index=df.index)
        total_weight = 0.0

        for col, weight in weights.items():
            if col in df.columns and not df[col].isna().all():
                # 归一化到 [0, 1]
                vals = df[col].fillna(0)
                max_val = vals.max()
                if max_val > 0:
                    normalized = vals / max_val
                else:
                    normalized = vals
                confidence += weight * normalized
                total_weight += weight

        if total_weight > 0:
            confidence /= total_weight

        return confidence
