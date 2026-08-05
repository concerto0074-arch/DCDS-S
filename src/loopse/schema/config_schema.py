"""
ConfigSchema — 强类型配置校验系统

使用 Pydantic 定义所有超参数的验证逻辑,
确保管线参数的类型安全和约束合规
"""

from typing import Optional
from pydantic import BaseModel, ConfigDict, Field
import logging

logger = logging.getLogger("loopse")


class PipelineConfig(BaseModel):
    """管线级别配置"""
    model_config = ConfigDict(extra="allow")

    use_tensor: bool = True
    use_manifold: bool = True
    use_hierarchical_tad: bool = False
    auto_resolution: bool = False


class DataConfig(BaseModel):
    """数据配置"""
    model_config = ConfigDict(extra="allow")

    cool_path: str = ""
    gt_path: str = ""
    chrom: str = "chr21"
    resolution: int = Field(default=10000, gt=0)
    downsample_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    n_replicas: int = Field(default=5, gt=0)
    seed: int = 42
    normalize: bool = False


class DetectorConfig(BaseModel):
    """Loop 检测器配置"""
    model_config = ConfigDict(extra="allow")

    fdr_threshold: float = Field(default=0.05, gt=0.0, le=1.0)
    threshold_sigma: float = Field(default=2.0, gt=0.0)
    alpha_nb: float = Field(default=0.0, ge=0.0)  # 0 = 自动估计
    min_dist: int = Field(default=5, gt=0)
    scaling_factor: float = Field(default=1.0, gt=0.0)  # 1.0 = 自动缩放
    od_ratio_floor: float = Field(default=1.0, gt=0.0)
    od_ratio_short_range: float = Field(default=1.0, gt=0.0)
    short_range_threshold: int = Field(default=15, gt=0)
    donut_w_size: int = Field(default=9, gt=0)
    donut_hollow: int = Field(default=3, ge=0)
    donut_strict_floor: float = Field(default=0.0, ge=0.0)  # 0 = 禁用 donut 过滤
    score_floor: float = Field(default=1.0, gt=0.0)
    apa_floor: float = Field(default=0.0, ge=0.0)  # 0 = 禁用 APA ratio 过滤
    nms_radius: int = Field(default=7, gt=0)  # non-maximum-suppression radius (bins)
    min_loop_distance: int = Field(default=5, gt=0)
    signal_floor: float = Field(default=0.01, ge=0.0)
    soft_peak_tolerance: float = Field(default=0.25, ge=0.0, lt=1.0)
    adaptive_strict_filter: bool = False
    strict_filter_min_bins: int = Field(default=300, gt=0)
    strict_filter_min_candidates: int = Field(default=100, gt=0)
    strict_donut_floor: float = Field(default=1.0, ge=0.0)
    strict_apa_floor: float = Field(default=1.0, ge=0.0)
    anchor_refine_radius: int = Field(default=3, ge=0)
    # Optional dual-source detection and HiCCUPS-style 4-kernel filter (off by default)
    use_raw_for_candidates: bool = False
    enable_4kernel_filter: bool = False
    four_kernel_min_ratio: float = Field(default=1.0, ge=0.0)
    four_kernel_w: int = Field(default=9, gt=0)
    four_kernel_hollow: int = Field(default=3, gt=0)
    hiccups_compatible_diagnostic: bool = False
    hiccups_snap_tolerance_bp: int = Field(default=200000, gt=0)


class ManifoldConfigSchema(BaseModel):
    """流形降噪配置"""
    model_config = ConfigDict(extra="allow")

    n_pca_components: int = Field(default=20, gt=0)
    n_embed_components: int = Field(default=10, gt=0)
    n_neighbors: int = Field(default=10, gt=0)
    rsvd_q: int = Field(default=2, gt=0)
    rsvd_p: int = Field(default=5, gt=0)
    alpha: float = Field(default=0.3, ge=0.0, le=1.0)
    tad_size_threshold: int = Field(default=200, gt=0)


class TensorConfigSchema(BaseModel):
    """张量引擎配置"""
    model_config = ConfigDict(extra="allow")

    rank: int = Field(default=0, ge=0)  # 0 = 自动
    target_res: int = Field(default=1000, gt=0)
    min_sr_fit_score: float = Field(default=60.0, ge=0.0, le=100.0)
    high_conf_sr_fit_score: float = Field(default=80.0, ge=0.0, le=100.0)
    min_sr_r2: float = Field(default=0.95, ge=0.0, le=1.0)
    min_sr_snr_db: float = Field(default=8.0)
    small_matrix_full_sr_min_bins: int = Field(default=300, gt=0)
    n_replicas: int = Field(default=5, gt=0)
    seed: int = 42
    normalize: bool = False


class StructEntropyConfigSchema(BaseModel):
    """结构熵配置"""
    model_config = ConfigDict(extra="allow")

    max_levels: int = Field(default=3, gt=0)
    inter_tad_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    min_tad_size: int = Field(default=5, gt=0)
    entropy_threshold: float = Field(default=0.0, ge=0.0)
    auto_best_bin: bool = False


# 类型别名 (避免与引擎层 Config 同名冲突)
PipelineConfig = PipelineConfig
DataConfig = DataConfig
DetectorConfig = DetectorConfig
ManifoldConfig = ManifoldConfigSchema
TensorConfig = TensorConfigSchema
StructEntropyConfig = StructEntropyConfigSchema
