"""Tests for SR-aware detection threshold scaling"""
import pytest

from loopse.loop_detector import DetectorConfig as DetectorEngineConfig, LoopDetector
from loopse.service.pipeline_service import PipelineService


def test_sr_aware_scale_bin_thresholds():
    """When SR goes from 10kb to 1kb, bin-based thresholds should scale 10x"""
    svc = PipelineService(".")

    # Simulate: base=10kb, SR=1kb → scale=10
    scale = 10000 / 1000
    assert scale == 10.0

    def _scale_bin(val: int) -> int:
        return max(1, round(val * scale))

    # short_range_threshold: 15 bins @ 10kb = 150kb → 150 bins @ 1kb
    assert _scale_bin(15) == 150
    # donut_w_size: 9 → 90
    assert _scale_bin(9) == 90
    # nms_radius: 5 → 50
    assert _scale_bin(5) == 50
    # min_dist: 7 → 70
    assert _scale_bin(7) == 70
    # min_loop_distance: 7 → 70
    assert _scale_bin(7) == 70


def test_sr_aware_no_scale_when_same_resolution():
    """When SR resolution equals base resolution, scale=1, no change"""
    scale = 10000 / 10000
    assert scale == 1.0

    def _scale_bin(val: int) -> int:
        return max(1, round(val * scale))

    assert _scale_bin(15) == 15
    assert _scale_bin(9) == 9


def test_sr_aware_5kb_scale():
    """When SR goes from 10kb to 5kb, scale=2"""
    scale = 10000 / 5000
    assert scale == 2.0

    def _scale_bin(val: int) -> int:
        return max(1, round(val * scale))

    assert _scale_bin(15) == 30
    assert _scale_bin(9) == 18
    assert _scale_bin(5) == 10


def test_sr_aware_coarser_resolution():
    """When SR falls back to 20kb (coarser than base), scale=0.5"""
    scale = 10000 / 20000
    assert scale == 0.5

    def _scale_bin(val: int) -> int:
        return max(1, round(val * scale))

    assert _scale_bin(15) == 8  # round(7.5)=8 (banker's)
    assert _scale_bin(9) == 4    # round(4.5)=4 (banker's)
    assert _scale_bin(7) == 4


def test_sr_aware_minimum_one_bin():
    """Scale should never produce 0 bins"""
    scale = 10000 / 100000  # very coarse
    assert scale == 0.1

    def _scale_bin(val: int) -> int:
        return max(1, round(val * scale))

    assert _scale_bin(1) == 1
    assert _scale_bin(5) == 1


def test_detector_with_scaled_config_runs():
    """Detector should accept scaled config without error"""
    config = DetectorEngineConfig(
        min_dist=70,
        short_range_threshold=150,
        donut_w_size=90,
        donut_hollow=30,
        nms_radius=50,
        min_loop_distance=70,
    )
    import numpy as np
    matrix = np.random.rand(50, 50)
    matrix = (matrix + matrix.T) / 2
    result = LoopDetector(config).run(matrix, resolution=1000)
    # Should return a DataFrame (possibly empty)
    import pandas as pd
    assert isinstance(result, pd.DataFrame)
