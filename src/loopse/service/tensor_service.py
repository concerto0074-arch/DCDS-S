"""
TensorService — 张量引擎的服务层封装

提供:
- run_pipeline: 管线集成接口 (含 current_resolution 参数)
- fit_score 属性 (修复: 使用 last_fit_score 而非 fit_score)
"""

import numpy as np
from typing import Dict, Optional
import logging

from ..tensor_engine import TensorEngine, TensorConfig

logger = logging.getLogger("loopse")


class TensorService:
    """张量服务: 封装 TensorEngine 的管线接口"""

    def __init__(self, config: Optional[Dict] = None):
        if config is None:
            config = {}
        tensor_config = TensorConfig(
            rank=config.get("rank", 0),
            n_replicas=config.get("n_replicas", 5),
            target_res=config.get("target_res", 1000),
            min_sr_fit_score=config.get("min_sr_fit_score", 60.0),
            high_conf_sr_fit_score=config.get("high_conf_sr_fit_score", 80.0),
            min_sr_r2=config.get("min_sr_r2", 0.95),
            min_sr_snr_db=config.get("min_sr_snr_db", 8.0),
            seed=config.get("seed", 42),
            normalize=config.get("normalize", False),
        )
        self.engine = TensorEngine(tensor_config)
        self.config = tensor_config
        self._result: Optional[Dict] = None

    def run_pipeline(self, matrix: np.ndarray,
                     current_resolution: int = 10000,
                     tad_mask: Optional[np.ndarray] = None) -> Dict:
        """
        运行张量分解管线

        使用 current_resolution 参数，返回结果字典 (含 "fit_score")。
        """
        self._result = self.engine.run(matrix, tad_mask, current_resolution)
        return self._result

    @property
    def fit_score(self) -> float:
        """
        获取最近的 fit_score
        """
        return self.engine.last_fit_score

    def get_reconstructed(self) -> Optional[np.ndarray]:
        """获取重建矩阵"""
        if self._result is None:
            return None
        return self._result.get("reconstructed")

    def get_sr_matrix(self) -> Optional[np.ndarray]:
        """获取超分辨率矩阵"""
        if self._result is None:
            return None
        return self._result.get("sr_matrix")
