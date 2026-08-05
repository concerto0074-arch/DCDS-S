"""
ValidationService — 验证服务层封装

提供管线级别的验证接口, 包括 APA 分析和金标准对比
"""

import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger("loopse")


class ValidationService:
    """验证服务: APA 分析 + 金标准评估"""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}

    def run_apa(self, loops_df, matrix: np.ndarray,
                resolution: int = 10000, window: int = 10,
                bin_offset: int = 0) -> Dict:
        """运行 APA 分析"""
        from ..utils.apa import compute_apa
        return compute_apa(loops_df, matrix, resolution, window, bin_offset)

    def evaluate_against_gold_standard(self, loops_df, gt_path: str,
                                       chrom: str = "chr21",
                                       tolerance: int = 10) -> Dict:
        """对比金标准评估"""
        from ..evaluator import LoopEvaluator
        evaluator = LoopEvaluator(tolerance=tolerance)
        return evaluator.evaluate(loops_df, gt_path, chrom)
