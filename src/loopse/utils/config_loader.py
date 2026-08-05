"""
ConfigLoader — YAML 配置加载器

从 config/default.yaml 加载管线配置
"""

import yaml
from pathlib import Path
from typing import Dict, Optional
import logging

logger = logging.getLogger("loopse")

# 默认配置文件路径
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent.parent / "config" / "default.yaml"


def load_config(config_path: Optional[str] = None) -> Dict:
    """
    加载 YAML 配置文件

    Parameters
    ----------
    config_path : str, optional
        配置文件路径, 默认使用 config/default.yaml

    Returns
    -------
    dict
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    if not path.exists():
        logger.warning(f"Config file not found: {path}, using defaults")
        return _default_config()

    try:
        with open(path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info(f"Config loaded from: {path}")
        return config or {}
    except Exception as e:
        logger.error(f"Failed to load config: {e}, using defaults")
        return _default_config()


def _default_config() -> Dict:
    """硬编码的默认配置 (fallback)"""
    return {
        "pipeline": {
            "use_tensor": True,
            "use_manifold": True,
            "use_hierarchical_tad": False,
            "auto_resolution": False,
        },
        "data": {
            "cool_path": "data/raw/chr21_10kb_200bins.cool",
            "gt_path": "",
            "chrom": "chr21",
            "resolution": 10000,
            "downsample_rate": 0.0,
            "n_replicas": 5,
            "seed": 42,
            "normalize": False,
        },
        "struct_entropy": {
            "max_levels": 3,
            "inter_tad_weight": 0.3,
            "min_tad_size": 5,
            "entropy_threshold": 0.0,
        },
        "tensor": {
            "rank": 0,
            "target_res": 1000,
            "min_sr_fit_score": 60.0,
            "high_conf_sr_fit_score": 80.0,
            "min_sr_r2": 0.95,
            "min_sr_snr_db": 8.0,
            "small_matrix_full_sr_min_bins": 300,
        },
        "manifold": {
            "n_pca_components": 20,
            "n_embed_components": 10,
            "n_neighbors": 10,
            "alpha": 0.3,
            "rsvd_q": 2,
            "rsvd_p": 5,
            "tad_size_threshold": 200,
        },
        "detector": {
            "fdr_threshold": 0.05,
            "threshold_sigma": 2.0,
            "alpha_nb": 0.0,
            "min_dist": 5,
            "scaling_factor": 1.0,
            "od_ratio_floor": 1.0,
            "od_ratio_short_range": 1.0,
            "short_range_threshold": 15,
            "donut_w_size": 9,
            "donut_hollow": 3,
            "donut_strict_floor": 0.0,
            "score_floor": 1.0,
            "apa_floor": 0.0,
            "nms_radius": 7,
            "min_loop_distance": 5,
            "signal_floor": 0.01,
            "soft_peak_tolerance": 0.25,
            "adaptive_strict_filter": False,
            "strict_filter_min_bins": 300,
            "strict_filter_min_candidates": 100,
            "strict_donut_floor": 1.0,
            "strict_apa_floor": 1.0,
            "anchor_refine_radius": 3,
            "use_raw_for_candidates": False,
            "enable_4kernel_filter": False,
            "four_kernel_min_ratio": 1.0,
            "four_kernel_w": 9,
            "four_kernel_hollow": 3,
            "hiccups_compatible_diagnostic": False,
            "hiccups_snap_tolerance_bp": 200000,
        },
    }
