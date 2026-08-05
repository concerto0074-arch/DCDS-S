"""Tests for APA (Aggregate Peak Analysis)"""
import numpy as np
import pandas as pd
import pytest
from loopse.utils.apa import compute_apa


def test_p2ll():
    """P2LL 计算"""
    n = 100
    matrix = np.random.rand(n, n) * 0.1
    matrix = (matrix + matrix.T) / 2.0

    # 在 (30, 60) 处添加强信号
    matrix[29:32, 59:62] += 10.0

    loops_df = pd.DataFrame({
        "start1": [300000],
        "start2": [600000],
    })

    result = compute_apa(loops_df, matrix, resolution=10000, window=5)
    assert result["p2ll"] > 1.0


def test_z_score():
    """Z-score 计算"""
    n = 100
    matrix = np.random.rand(n, n) * 0.1
    matrix = (matrix + matrix.T) / 2.0
    matrix[29:32, 59:62] += 10.0

    loops_df = pd.DataFrame({
        "start1": [300000],
        "start2": [600000],
    })

    result = compute_apa(loops_df, matrix, resolution=10000, window=5)
    assert result["z_score"] > 0


def test_empty_loops():
    """空 loop 处理"""
    n = 50
    matrix = np.random.rand(n, n)

    loops_df = pd.DataFrame()
    result = compute_apa(loops_df, matrix, resolution=10000)
    assert result["p2ll"] == 0.0
    assert result["z_score"] == 0.0
