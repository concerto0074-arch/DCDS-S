"""
ManifoldService — 流形降噪引擎的服务层封装
"""

import numpy as np
from typing import Dict, Optional
import logging

from ..manifold_denoise import ManifoldDenoiseEngine, ManifoldConfig

logger = logging.getLogger("loopse")


class ManifoldService:
    """流形降噪服务: 封装 ManifoldDenoiseEngine 的管线接口"""

    def __init__(self, config: Optional[Dict] = None):
        if config is None:
            config = {}
        manifold_config = ManifoldConfig(
            n_pca_components=config.get("n_pca_components", 20),
            n_embed_components=config.get("n_embed_components", 10),
            n_neighbors=config.get("n_neighbors", 10),
            rsvd_q=config.get("rsvd_q", 2),
            rsvd_p=config.get("rsvd_p", 5),
            alpha=config.get("alpha", 0.3),
            tad_size_threshold=config.get("tad_size_threshold", 200),
        )
        self.engine = ManifoldDenoiseEngine(manifold_config)
        self.config = manifold_config
        self._result: Optional[Dict] = None

    def run_pipeline(self, matrix: np.ndarray,
                     tad_mask: Optional[np.ndarray] = None,
                     tads: Optional[list] = None) -> Dict:
        """运行流形降噪管线"""
        self._result = self.engine.run(matrix, tad_mask, tads)
        return self._result

    def get_denoised(self) -> Optional[np.ndarray]:
        """获取降噪矩阵"""
        if self._result is None:
            return None
        return self._result.get("denoised")
