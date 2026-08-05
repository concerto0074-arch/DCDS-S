"""Tests for StructEntropy Engine"""
import numpy as np
import pytest
from loopse.struct_entropy import StructEntropyEngine, StructEntropyConfig


def test_basic_tad_detection():
    """基本 TAD 检测"""
    np.random.seed(42)
    n = 100
    matrix = np.random.rand(n, n) * 0.1
    # 添加两个块对角结构 (模拟 TAD)
    matrix[10:30, 10:30] += 1.0
    matrix[50:80, 50:80] += 1.0
    matrix = (matrix + matrix.T) / 2.0

    engine = StructEntropyEngine(StructEntropyConfig(max_levels=2))
    result = engine.run(matrix)

    assert "tads" in result
    assert "tad_mask" in result
    assert "entropy_weight" in result
    assert len(result["tads"]) > 0
    assert result["tad_mask"].shape == (n, n)


def test_2d_entropy():
    """二维结构熵计算"""
    n = 50
    matrix = np.eye(n) + np.random.rand(n, n) * 0.01
    matrix = (matrix + matrix.T) / 2.0

    engine = StructEntropyEngine()
    tads = [type('TAD', (), {'start': i, 'end': i+1})() for i in range(n)]
    entropy = engine._compute_2d_entropy(matrix, tads)
    assert entropy >= 0


def test_auto_best_bin():
    """自动分辨率选择"""
    n = 100
    # 密集矩阵
    dense = np.random.rand(n, n)
    dense = (dense + dense.T) / 2.0
    res = StructEntropyEngine.auto_select_resolution(dense)
    assert res <= 10000

    # 稀疏矩阵
    sparse = np.zeros((n, n))
    sparse[np.random.rand(n, n) < 0.02] = 1.0
    res = StructEntropyEngine.auto_select_resolution(sparse)
    assert res >= 10000


def test_soft_tad_mask():
    """软 TAD mask (inter_tad_weight=0.3)"""
    n = 50
    matrix = np.eye(n)
    config = StructEntropyConfig(inter_tad_weight=0.3)
    engine = StructEntropyEngine(config)
    result = engine.run(matrix)

    mask = result["tad_mask"]
    # Inter-TAD 区域应为 0.3
    assert mask[0, n-1] == pytest.approx(0.3, abs=0.01)


def test_flatten_tads():
    """TAD 展平为 List[List[int]] 格式"""
    n = 30
    matrix = np.eye(n) + np.random.rand(n, n) * 0.1
    matrix = (matrix + matrix.T) / 2.0

    engine = StructEntropyEngine(StructEntropyConfig(max_levels=1))
    result = engine.run(matrix)

    tad_list = result["tads"]
    assert isinstance(tad_list, list)
    for tad in tad_list:
        assert isinstance(tad, list)
        assert len(tad) == 2
