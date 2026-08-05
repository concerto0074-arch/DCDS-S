"""
StructEntropyService — 结构熵引擎的服务层封装

提供:
- run_pipeline: 管线集成接口
- auto_select_resolution: 自动分辨率选择
- get_tads: 获取 TAD 列表
"""

import numpy as np
from typing import Dict, Optional
import logging

from ..struct_entropy import StructEntropyEngine, StructEntropyConfig

logger = logging.getLogger("loopse")


class StructEntropyService:
    """结构熵服务: 封装 StructEntropyEngine 的管线接口"""

    def __init__(self, config: Optional[Dict] = None):
        if config is None:
            config = {}
        se_config = StructEntropyConfig(
            max_levels=config.get("max_levels", 3),
            inter_tad_weight=config.get("inter_tad_weight", 0.3),
            min_tad_size=config.get("min_tad_size", 5),
            entropy_threshold=config.get("entropy_threshold", 0.0),
            auto_best_bin=config.get("auto_best_bin", False),
        )
        self.engine = StructEntropyEngine(se_config)
        self.config = se_config
        self._result: Optional[Dict] = None

    def run_pipeline(self, matrix: np.ndarray, resolution: int = 10000) -> Dict:
        """运行结构熵分析管线"""
        self._result = self.engine.run(matrix, resolution)
        return self._result

    def auto_select_resolution(self, matrix: np.ndarray) -> int:
        """自动选择最佳分辨率"""
        return StructEntropyEngine.auto_select_resolution(matrix)

    def get_tads(self) -> list:
        """获取 TAD 列表"""
        if self._result is None:
            return []
        return self._result.get("tads", [])

    def get_tad_mask(self) -> Optional[np.ndarray]:
        """获取 TAD mask"""
        if self._result is None:
            return None
        return self._result.get("tad_mask")

    def get_entropy_weight(self) -> Optional[np.ndarray]:
        """获取熵权重矩阵"""
        if self._result is None:
            return None
        return self._result.get("entropy_weight")
