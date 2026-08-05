"""
HiCRepository — Hi-C 数据仓储层

核心功能:
1. .cool 文件加载
2. ICE 均衡化
3. 下采样
4. 矩阵预处理 (对称化, NaN 处理)
5. 不强制依赖 cooler 的内置平衡权重
"""

import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path
import logging

logger = logging.getLogger("loopse")

try:
    import cooler
    HAS_COOLER = True
except ImportError:
    HAS_COOLER = False
    logger.warning("cooler not available, HiCRepository will have limited functionality")

try:
    import hic2cool
    HAS_HIC2COOL = True
except ImportError:
    HAS_HIC2COOL = False

import tempfile
import os


class HiCRepository:
    """Hi-C 数据仓储: 管理数据加载和预处理"""

    def __init__(self, cool_path: Optional[str] = None, resolution: Optional[int] = None):
        self.cool_path = cool_path
        self.resolution = resolution
        self._cooler = None
        self._matrix_cache: Dict[str, np.ndarray] = {}

    def load(self, cool_path: Optional[str] = None, resolution: Optional[int] = None) -> "HiCRepository":
        """加载 .cool / .mcool / .hic 文件

        对于 .mcool 多分辨率文件，自动解析可用分辨率。
        对于 .hic 文件，使用 hic2cool 转换为临时 .cool 后加载。
        可通过 resolution 参数指定目标分辨率，否则选择最小分辨率。
        """
        path = cool_path or self.cool_path
        res = resolution or self.resolution
        if path is None:
            raise ValueError("No cool path specified")

        if not HAS_COOLER:
            raise ImportError("cooler package required for loading .cool files")

        logger.info(f"Loading cool file: {path}")

        # 处理 .hic 文件: hic2cool 转换为 .cool
        if str(path).endswith(".hic"):
            if not HAS_HIC2COOL:
                raise ImportError("hic2cool package required for loading .hic files. Install with: pip install hic2cool")
            hic_res = res or 10000
            hic_path = Path(str(path))
            cool_name = hic_path.stem + f"_{hic_res}.cool"
            cool_dir = hic_path.parent
            tmp_cool = str(cool_dir / cool_name)
            if not os.path.exists(tmp_cool):
                logger.info(f"Converting .hic to .cool: resolution={hic_res}, output={tmp_cool}")
                hic2cool.hic2cool_convert(str(path), tmp_cool, hic_res, nproc=1, silent=True)
                logger.info(f"Conversion complete")
            else:
                logger.info(f"Using cached .cool conversion: {tmp_cool}")
            path = tmp_cool

        # 处理 .mcool 多分辨率文件
        if str(path).endswith(".mcool") and "::" not in str(path):
            uris = cooler.fileops.list_coolers(str(path))
            if not uris:
                raise ValueError(f"No coolers found in mcool file: {path}")

            # 解析可用分辨率: URI 格式为 "/resolutions/10000"
            res_map = {}
            for uri in uris:
                if "/resolutions/" in uri:
                    try:
                        r_val = int(uri.split("/resolutions/")[1].strip("/"))
                        res_map[r_val] = uri
                    except (ValueError, IndexError):
                        continue

            if res is not None:
                if res in res_map:
                    full_uri = f"{path}::{res_map[res]}"
                    logger.info(f"Using mcool resolution: {res} -> {full_uri}")
                    self._cooler = cooler.Cooler(full_uri)
                else:
                    raise ValueError(
                        f"Resolution {res} not found in mcool. "
                        f"Available resolutions: {sorted(res_map.keys())}"
                    )
            else:
                # 默认选择最小分辨率
                if res_map:
                    min_res = min(res_map.keys())
                    full_uri = f"{path}::{res_map[min_res]}"
                    logger.info(f"Auto-selecting smallest mcool resolution: {min_res} -> {full_uri}")
                    self._cooler = cooler.Cooler(full_uri)
                else:
                    self._cooler = cooler.Cooler(f"{path}::{uris[0]}")
        else:
            self._cooler = cooler.Cooler(path)

        self.cool_path = path
        return self

    def _normalize_chrom(self, chrom: str) -> str:
        """归一化染色体名称，兼容 'chr1' 和 '1' 两种格式"""
        if self._cooler is None:
            return chrom
        available = self._cooler.chromnames
        if chrom in available:
            return chrom
        # 尝试加/去 'chr' 前缀
        if chrom.startswith("chr"):
            alt = chrom[3:]
        else:
            alt = f"chr{chrom}"
        if alt in available:
            logger.info(f"Chrom name normalized: {chrom} -> {alt}")
            return alt
        raise ValueError(f"Chromosome '{chrom}' not found. Available: {available[:5]}...")

    def get_matrix(self, chrom: str, balance: bool = False,
                   downsample: float = 0.0) -> Tuple[np.ndarray, int, int]:
        """
        获取指定染色体的接触矩阵

        Parameters
        ----------
        chrom : str
            染色体名称 (支持 'chr1' 和 '1' 两种格式)
        balance : bool
            是否使用 ICE 均衡化
        downsample : float
            下采样率 (0=不下采样)

        Returns
        -------
        (matrix, resolution, bin_offset)
        bin_offset : 第一个 bin 的基因组起始坐标 (bp)
        """
        if self._cooler is None:
            raise RuntimeError("Cool file not loaded. Call load() first.")

        chrom = self._normalize_chrom(chrom)
        resolution = self._cooler.binsize

        if balance:
            try:
                matrix = self._cooler.matrix(balance=True).fetch(chrom)
            except Exception:
                logger.warning("ICE balance weights not available, using raw matrix")
                matrix = self._cooler.matrix(balance=False).fetch(chrom)
        else:
            matrix = self._cooler.matrix(balance=False).fetch(chrom)

        # 转为 float32 节省内存（全染色体 10kb 矩阵可达 ~5GB float64）
        matrix = np.array(matrix, dtype=np.float32)
        bins_df = self._cooler.bins().fetch(chrom)
        bin_offset = int(bins_df['start'].iloc[0])

        row_signal = np.nansum(matrix, axis=1) + np.nansum(matrix, axis=0)
        nonzero_bins = np.where(row_signal > 0)[0]
        if len(nonzero_bins) > 0:
            first = int(nonzero_bins[0])
            last = int(nonzero_bins[-1]) + 1
            if first > 0 or last < matrix.shape[0]:
                matrix = matrix[first:last, first:last]
                bin_offset = int(bins_df['start'].iloc[first])
                logger.info(
                    f"Trimmed empty flanks: bins {first}-{last}, "
                    f"bin_offset={bin_offset}"
                )

        # 下采样
        if downsample > 0 and downsample < 1.0:
            rng = np.random.default_rng(42)
            mask = rng.random(matrix.shape) < downsample
            matrix = matrix * mask

        # 预处理
        matrix = self._preprocess(matrix)

        logger.info(f"Matrix shape: {matrix.shape}, resolution: {resolution}, bin_offset: {bin_offset}")
        return matrix, resolution, bin_offset

    def get_chromosomes(self) -> list:
        """获取可用染色体列表"""
        if self._cooler is None:
            return []
        return list(self._cooler.chromnames)

    @staticmethod
    def _preprocess(matrix: np.ndarray) -> np.ndarray:
        """预处理: 对称化 + NaN 处理"""
        # NaN 处理 (in-place 避免大矩阵 OOM)
        nan_mask = np.isnan(matrix)
        matrix[nan_mask] = 0.0
        posinf_mask = np.isposinf(matrix)
        matrix[posinf_mask] = 0.0
        neginf_mask = np.isneginf(matrix)
        matrix[neginf_mask] = 0.0
        del nan_mask, posinf_mask, neginf_mask

        # 非负约束
        np.maximum(matrix, 0, out=matrix)

        # 对称化
        matrix = (matrix + matrix.T) / 2.0

        return matrix
