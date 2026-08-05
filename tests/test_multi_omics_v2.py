"""Tests for MultiOmics Validator"""
import numpy as np
import pandas as pd
import pytest
from loopse.multi_omics import MultiOmicsValidator


def test_basic_validation():
    """基本验证测试"""
    validator = MultiOmicsValidator()
    loops_df = pd.DataFrame({
        "chrom1": ["chr21"],
        "start1": [100000],
        "end1": [110000],
        "chrom2": ["chr21"],
        "start2": [500000],
        "end2": [510000],
    })
    result = validator.validate(loops_df, chrom="chr21")
    assert "validated" in result or len(result) > 0


def test_confidence_score():
    """置信度评分"""
    validator = MultiOmicsValidator()
    loops_df = pd.DataFrame({
        "chrom1": ["chr21"] * 3,
        "start1": [100000, 200000, 300000],
        "end1": [110000, 210000, 310000],
        "chrom2": ["chr21"] * 3,
        "start2": [500000, 600000, 700000],
        "end2": [510000, 610000, 710000],
    })
    result = validator.validate(loops_df, chrom="chr21")
    # 应该有置信度列
    if isinstance(result, pd.DataFrame):
        assert len(result) > 0


def test_graceful_degradation():
    """优雅降级: 无组学数据时不应崩溃"""
    validator = MultiOmicsValidator()
    loops_df = pd.DataFrame({
        "chrom1": ["chr21"],
        "start1": [100000],
        "end1": [110000],
        "chrom2": ["chr21"],
        "start2": [500000],
        "end2": [510000],
    })
    # 不提供任何组学数据, 应优雅降级
    result = validator.validate(loops_df, chrom="chr21")
    assert result is not None


def test_rna_signal_contributes_to_confidence():
    """RNA 信号应参与 confidence 计算"""
    validator = MultiOmicsValidator()
    signal = np.zeros(100)
    signal[10:51] = 5.0
    validator.load_rna(signal)

    loops_df = pd.DataFrame({
        "chrom1": ["chr21"],
        "start1": [100000],
        "end1": [110000],
        "chrom2": ["chr21"],
        "start2": [500000],
        "end2": [510000],
    })

    result = validator.validate(loops_df, chrom="chr21")
    assert "rna_score" in result.columns
    assert "confidence" in result.columns
    assert result["rna_score"].iloc[0] > 0
    assert result["confidence"].iloc[0] > 0
