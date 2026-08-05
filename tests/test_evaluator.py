"""Tests for LoopEvaluator"""
import numpy as np
import pandas as pd
import pytest
import tempfile
from pathlib import Path
from loopse.evaluator import LoopEvaluator


def _make_gt_bedpe(path, loops):
    """创建测试用 BEDPE 文件"""
    with open(path, 'w') as f:
        for loop in loops:
            c1, s1, e1, c2, s2, e2 = loop
            f.write(f"{c1}\t{s1}\t{e1}\t{c2}\t{s2}\t{e2}\n")


def test_bedpe_format():
    """BEDPE 格式加载"""
    with tempfile.TemporaryDirectory() as tmp:
        gt_path = Path(tmp) / "gt.bedpe"
        _make_gt_bedpe(gt_path, [
            ("chr21", 100000, 110000, "chr21", 500000, 510000),
        ])

        evaluator = LoopEvaluator(tolerance=10)
        gt_df = evaluator._load_gold_standard(str(gt_path), "chr21")
        assert len(gt_df) == 1


def test_chr_prefix():
    """chr 前缀自适应"""
    with tempfile.TemporaryDirectory() as tmp:
        gt_path = Path(tmp) / "gt.bedpe"
        # 不带 chr 前缀
        with open(gt_path, 'w') as f:
            f.write("21\t100000\t110000\t21\t500000\t510000\n")

        evaluator = LoopEvaluator(tolerance=10)
        gt_df = evaluator._load_gold_standard(str(gt_path), "chr21")
        assert len(gt_df) == 1


def test_empty_input():
    """空输入处理"""
    evaluator = LoopEvaluator(tolerance=10)

    pred_df = pd.DataFrame()
    with tempfile.TemporaryDirectory() as tmp:
        gt_path = Path(tmp) / "gt.bedpe"
        _make_gt_bedpe(gt_path, [
            ("chr21", 100000, 110000, "chr21", 500000, 510000),
        ])
        result = evaluator.evaluate(pred_df, str(gt_path), "chr21")
        assert result["f1"] == 0


def test_basic_evaluation():
    """基本评估测试"""
    with tempfile.TemporaryDirectory() as tmp:
        gt_path = Path(tmp) / "gt.bedpe"
        _make_gt_bedpe(gt_path, [
            ("chr21", 100000, 110000, "chr21", 500000, 510000),
        ])

        pred_df = pd.DataFrame({
            "chrom1": ["chr21"],
            "start1": [100000],
            "end1": [110000],
            "chrom2": ["chr21"],
            "start2": [500000],
            "end2": [510000],
        })

        evaluator = LoopEvaluator(tolerance=10)
        result = evaluator.evaluate(pred_df, str(gt_path), "chr21")
        assert result["tp"] == 1
        assert result["precision"] == 1.0


def test_tolerance_is_in_bins_not_bp():
    """容差应按 bins 解释, 而不是直接按 bp 比较"""
    with tempfile.TemporaryDirectory() as tmp:
        gt_path = Path(tmp) / "gt.bedpe"
        _make_gt_bedpe(gt_path, [
            ("chr21", 100000, 110000, "chr21", 500000, 510000),
        ])

        pred_df = pd.DataFrame({
            "chrom1": ["chr21"],
            "start1": [110000],
            "end1": [120000],
            "chrom2": ["chr21"],
            "start2": [510000],
            "end2": [520000],
        })

        evaluator = LoopEvaluator(tolerance=10, resolution=10000)
        result = evaluator.evaluate(pred_df, str(gt_path), "chr21")
        assert result["tp"] == 1


def test_in_range_metrics_only_count_matrix_coverage():
    """in-range 指标应只统计矩阵覆盖范围内的 GS loop"""
    with tempfile.TemporaryDirectory() as tmp:
        gt_path = Path(tmp) / "gt.bedpe"
        _make_gt_bedpe(gt_path, [
            ("chr21", 100000, 110000, "chr21", 500000, 510000),
            ("chr21", 2100000, 2110000, "chr21", 2500000, 2510000),
        ])

        pred_df = pd.DataFrame({
            "chrom1": ["chr21"],
            "start1": [100000],
            "end1": [110000],
            "chrom2": ["chr21"],
            "start2": [500000],
            "end2": [510000],
        })

        evaluator = LoopEvaluator(tolerance=1, resolution=10000)
        result = evaluator.evaluate(
            pred_df,
            str(gt_path),
            "chr21",
            matrix_size_bins=200,
        )

        assert result["tp"] == 1
        assert result["fn"] == 1
        assert result["in_range_gt"] == 1
        assert result["in_range_tp"] == 1
        assert result["in_range_fn"] == 0
        assert result["in_range_recall"] == 1.0


def test_multi_tolerance_keeps_resolution_for_bin_conversion():
    """多容差诊断应复用当前 evaluator 的 resolution"""
    with tempfile.TemporaryDirectory() as tmp:
        gt_path = Path(tmp) / "gt.bedpe"
        _make_gt_bedpe(gt_path, [
            ("chr21", 200000, 210000, "chr21", 600000, 610000),
        ])

        pred_df = pd.DataFrame({
            "chrom1": ["chr21"],
            "start1": [225000],
            "end1": [235000],
            "chrom2": ["chr21"],
            "start2": [625000],
            "end2": [635000],
        })

        evaluator = LoopEvaluator(tolerance=1, resolution=25000)
        result = evaluator.multi_tolerance_diagnostic(
            pred_df,
            str(gt_path),
            "chr21",
            tolerances=[1],
        )

        assert result[1]["tp"] == 1
