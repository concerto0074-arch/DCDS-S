"""Tests for TensorEngine Super-Resolution"""
import numpy as np
import pytest
from loopse.tensor_engine import TensorEngine, TensorConfig


def test_basic_reconstruction():
    """基本张量重建"""
    n = 30
    matrix = np.random.rand(n, n)
    matrix = (matrix + matrix.T) / 2.0
    matrix = np.maximum(matrix, 0)

    engine = TensorEngine(TensorConfig(rank=5, n_replicas=3))
    result = engine.run(matrix, current_resolution=10000)

    assert "reconstructed" in result
    assert "fit_score" in result
    assert result["reconstructed"].shape == (n, n)


def test_svd_fallback():
    """SVD fallback (无 tensorly)"""
    n = 30
    matrix = np.random.rand(n, n)
    matrix = (matrix + matrix.T) / 2.0

    engine = TensorEngine(TensorConfig(rank=5))
    reconstructed, fit_score = engine._svd_fallback(matrix)

    assert reconstructed.shape == (n, n)
    assert 0 <= fit_score <= 100


def test_fit_score_computation():
    """fit_score 计算"""
    n = 20
    original = np.random.rand(n, n)
    original = (original + original.T) / 2.0

    # 完美重建
    fit = TensorEngine._compute_fit_score_from_matrices(original, original)
    assert fit == pytest.approx(100.0, abs=1.0)

    # 零重建
    fit = TensorEngine._compute_fit_score_from_matrices(original, np.zeros_like(original))
    assert fit < 50.0


def test_supported_sr_resolutions():
    """支持的 SR 分辨率列表"""
    supported = TensorEngine._get_supported_sr_resolutions(10000)
    assert 5000 in supported
    assert 2000 in supported
    assert 1000 in supported


def test_bilinear_interpolation():
    """双线性插值"""
    n = 20
    matrix = np.random.rand(n, n)
    matrix = (matrix + matrix.T) / 2.0

    sr = TensorEngine._bilinear_interpolation(matrix, 40)
    assert sr.shape == (40, 40)


def test_low_resolution_consistency():
    """低分辨率一致性修正"""
    n_lr = 10
    n_sr = 20
    sr_matrix = np.random.rand(n_sr, n_sr)
    lr_matrix = np.random.rand(n_lr, n_lr)

    corrected = TensorEngine._enforce_low_resolution_consistency(
        sr_matrix, lr_matrix, scale=2.0
    )
    assert corrected.shape == (n_sr, n_sr)


def test_run_returns_sr_quality_metadata():
    """run 应返回 SR 质量指标元数据"""
    n = 20
    matrix = np.random.rand(n, n)
    matrix = (matrix + matrix.T) / 2.0
    matrix = np.maximum(matrix, 0)

    engine = TensorEngine(TensorConfig(rank=4, n_replicas=3))
    result = engine.run(matrix, current_resolution=10000)

    assert "sr_quality" in result
    assert "r_squared" in result["sr_quality"]
    assert "snr_db" in result["sr_quality"]


def test_quality_gate_can_fallback_to_original_resolution():
    """当 SR 质量不达标时应回退到原始分辨率"""
    n = 20
    matrix = np.random.rand(n, n)
    matrix = (matrix + matrix.T) / 2.0
    matrix = np.maximum(matrix, 0)

    engine = TensorEngine(TensorConfig(
        rank=4,
        target_res=1000,
        min_sr_fit_score=0.0,
        high_conf_sr_fit_score=0.0,
        min_sr_r2=1.1,
        min_sr_snr_db=200.0,
    ))
    engine.last_fit_score = 100.0

    result = engine._quality_gated_super_resolution(matrix, current_resolution=10000)

    assert result["resolution"] == 10000
    assert result["matrix"].shape == matrix.shape
