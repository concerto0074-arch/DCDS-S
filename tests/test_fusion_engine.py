"""Tests for FusionEngine"""
import numpy as np
import pytest
from loopse.fusion_engine import FusionEngine, FusionConfig


def test_basic_fusion():
    """基本融合测试"""
    n = 50
    m_tensor = np.random.rand(n, n)
    m_manifold = np.random.rand(n, n)
    entropy_weight = np.ones((n, n))
    tad_mask = np.ones((n, n))

    engine = FusionEngine(FusionConfig())
    result = engine.run(m_tensor, m_manifold, entropy_weight, tad_mask)

    assert "fused_matrix" in result
    assert result["fused_matrix"].shape == (n, n)


def test_entropy_weighted_fusion():
    """熵权自适应融合"""
    n = 50
    m_tensor = np.random.rand(n, n) * 10
    m_manifold = np.random.rand(n, n) * 5
    entropy_weight = np.random.rand(n, n)
    tad_mask = np.ones((n, n))

    engine = FusionEngine()
    result = engine.run(m_tensor, m_manifold, entropy_weight, tad_mask)

    fused = result["fused_matrix"]
    assert fused.shape == (n, n)
    assert np.all(fused >= 0)


def test_tad_mask_constraint():
    """TAD mask 约束"""
    n = 50
    m_tensor = np.random.rand(n, n)
    m_manifold = np.random.rand(n, n)
    entropy_weight = np.ones((n, n))

    # TAD mask: 左半为 1, 右半为 0.3
    tad_mask = np.ones((n, n)) * 0.3
    tad_mask[:25, :25] = 1.0

    engine = FusionEngine()
    result = engine.run(m_tensor, m_manifold, entropy_weight, tad_mask)

    fused = result["fused_matrix"]
    # TAD 内信号应更强
    assert fused[:25, :25].mean() > fused[25:, 25:].mean()


def test_alignment():
    """矩阵对齐测试"""
    n = 50
    m1 = np.random.rand(n, n)
    m2 = np.random.rand(n, n)
    w = np.ones((n, n))
    mask = np.ones((n, n))

    engine = FusionEngine()
    result = engine.run(m1, m2, w, mask)
    assert result["fused_matrix"].shape == (n, n)
