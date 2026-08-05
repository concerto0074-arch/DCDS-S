"""Tests for ManifoldDenoise Engine"""
import numpy as np
import pytest
from loopse.manifold_denoise import ManifoldDenoiseEngine, ManifoldConfig


def test_rsvd():
    """随机化 SVD 降维"""
    n = 50
    matrix = np.random.rand(n, n)
    matrix = (matrix + matrix.T) / 2.0

    engine = ManifoldDenoiseEngine(ManifoldConfig(n_pca_components=10))
    U, S, Vt = engine._randomized_svd(matrix)

    assert U.shape[1] <= 15  # k + p
    assert len(S) <= 15


def test_isomap_with_tad():
    """Isomap + TAD 约束"""
    n = 50
    matrix = np.random.rand(n, n)
    matrix = (matrix + matrix.T) / 2.0
    matrix[10:30, 10:30] += 1.0

    tads = [[10, 30], [30, 50]]
    tad_mask = np.ones((n, n)) * 0.3
    tad_mask[10:30, 10:30] = 1.0

    engine = ManifoldDenoiseEngine(ManifoldConfig(n_embed_components=5, n_neighbors=5))
    result = engine.run(matrix, tad_mask, tads)

    assert "denoised" in result
    assert result["denoised"].shape == (n, n)


def test_self_tuning_kernel():
    """自调节核"""
    n = 30
    embedding = np.random.rand(n, 5)

    engine = ManifoldDenoiseEngine(ManifoldConfig(n_neighbors=3))
    similarity = engine._self_tuning_kernel(embedding)

    assert similarity.shape == (n, n)
    assert np.all(similarity >= 0)
    assert np.all(similarity <= 1.0001)


def test_pipeline():
    """完整管线测试"""
    n = 40
    matrix = np.random.rand(n, n) * 0.1
    matrix = (matrix + matrix.T) / 2.0
    matrix[5:20, 5:20] += 1.0

    engine = ManifoldDenoiseEngine(ManifoldConfig(
        n_pca_components=10, n_embed_components=5, n_neighbors=5
    ))
    result = engine.run(matrix)

    assert "denoised" in result
    assert result["denoised"].shape == (n, n)
    assert np.all(result["denoised"] >= 0)
