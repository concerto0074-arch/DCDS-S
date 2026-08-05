"""
LoopEvaluator — Loop 检测评估器

核心功能:
1. BEDPE / HiCCUPS 双格式金标准加载
2. chr 前缀自适应 (chr21 vs 21)
3. 自定义 tolerance 匹配
4. 多容差诊断报告
5. 空 loop 优雅处理
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from pathlib import Path
import logging

logger = logging.getLogger("loopse")


class LoopEvaluator:
    """Loop 检测评估器: 对比金标准计算 Precision/Recall/F1"""

    def __init__(self, tolerance: int = 10, resolution: int = 10000):
        """
        Parameters
        ----------
        tolerance : int
            匹配容差 (bins), 默认 10 bins = 100kb @ 10kb 分辨率
        resolution : int
            分辨率 (bp), 用于将 bin 容差换算为基因组坐标距离
        """
        self.tolerance = tolerance
        self.resolution = resolution

    def evaluate(self, pred_df: pd.DataFrame, gt_path: str,
                 chrom: str = "chr21",
                 matrix_size_bins: Optional[int] = None,
                 bin_offset: int = 0) -> Dict:
        """
        评估预测 loop 与金标准的匹配

        Parameters
        ----------
        pred_df : DataFrame
            预测 loop, 需包含 start1, start2 列
        gt_path : str
            金标准 BEDPE 文件路径
        chrom : str
            染色体名称

        Returns
        -------
        dict with keys: precision, recall, f1, tp, fp, fn, in_range_f1
        """
        # 加载金标准
        gt_df = self._load_gold_standard(gt_path, chrom)
        gt_in_range_df = self._filter_in_range_gold_standard(gt_df, matrix_size_bins, bin_offset)

        if len(pred_df) == 0 and len(gt_df) == 0:
            return {
                "precision": 0,
                "recall": 0,
                "f1": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "in_range_f1": 0,
                "in_range_recall": 0,
                "in_range_tp": 0,
                "in_range_fn": 0,
                "in_range_gt": 0,
            }

        if len(gt_df) == 0:
            return {
                "precision": 0,
                "recall": 0,
                "f1": 0,
                "tp": 0,
                "fp": len(pred_df),
                "fn": 0,
                "in_range_f1": 0,
                "in_range_recall": 0,
                "in_range_tp": 0,
                "in_range_fn": 0,
                "in_range_gt": 0,
            }

        if len(pred_df) == 0:
            in_range_gt = len(gt_in_range_df)
            return {
                "precision": 0,
                "recall": 0,
                "f1": 0,
                "tp": 0,
                "fp": 0,
                "fn": len(gt_df),
                "in_range_f1": 0,
                "in_range_recall": 0,
                "in_range_tp": 0,
                "in_range_fn": in_range_gt,
                "in_range_gt": in_range_gt,
            }

        # 匹配
        tp, matched_gt = self._match_loops(pred_df, gt_df)

        fp = len(pred_df) - tp
        fn = len(gt_df) - tp

        precision = tp / len(pred_df) if len(pred_df) > 0 else 0
        recall = tp / len(gt_df) if len(gt_df) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        in_range_tp = 0
        in_range_gt = len(gt_in_range_df)
        if in_range_gt > 0:
            in_range_tp, _ = self._match_loops(pred_df, gt_in_range_df)
        in_range_fn = max(in_range_gt - in_range_tp, 0)
        # in-range precision: only predictions matched to in-range GT are TP
        in_range_fp = len(pred_df) - in_range_tp
        in_range_precision = in_range_tp / len(pred_df) if len(pred_df) > 0 else 0
        in_range_recall = in_range_tp / in_range_gt if in_range_gt > 0 else 0
        in_range_f1 = (2 * in_range_precision * in_range_recall
                       / (in_range_precision + in_range_recall)
                       if (in_range_precision + in_range_recall) > 0 else 0)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "in_range_f1": in_range_f1,
            "in_range_recall": in_range_recall,
            "in_range_tp": in_range_tp,
            "in_range_fn": in_range_fn,
            "in_range_gt": in_range_gt,
        }

    def multi_tolerance_diagnostic(self, pred_df: pd.DataFrame,
                                    gt_path: str,
                                    chrom: str = "chr21",
                                    tolerances: list = None,
                                    matrix_size_bins: Optional[int] = None,
                                    bin_offset: int = 0) -> Dict:
        """多容差诊断报告"""
        if tolerances is None:
            tolerances = [2, 5, 10, 20]

        results = {}
        for tol in tolerances:
            evaluator = LoopEvaluator(tolerance=tol, resolution=self.resolution)
            results[tol] = evaluator.evaluate(
                pred_df,
                gt_path,
                chrom,
                matrix_size_bins=matrix_size_bins,
                bin_offset=bin_offset,
            )

        return results

    def _filter_in_range_gold_standard(self,
                                      gt_df: pd.DataFrame,
                                      matrix_size_bins: Optional[int],
                                      bin_offset: int = 0) -> pd.DataFrame:
        if len(gt_df) == 0 or matrix_size_bins is None:
            return gt_df.copy()

        min_coord = bin_offset
        max_coord = bin_offset + matrix_size_bins * self.resolution
        in_range_mask = (
            (gt_df["start1"] >= min_coord)
            & (gt_df["start2"] >= min_coord)
            & (gt_df["start1"] < max_coord)
            & (gt_df["start2"] < max_coord)
        )
        return gt_df[in_range_mask].copy()

    def _load_gold_standard(self, gt_path: str, chrom: str) -> pd.DataFrame:
        """
        加载金标准 BEDPE 文件

        支持 HiCCUPS 格式和标准 BEDPE 格式
        自动处理 chr 前缀
        """
        gt_path = Path(gt_path)
        if not gt_path.exists():
            logger.warning(f"Gold standard file not found: {gt_path}")
            return pd.DataFrame()

        try:
            # 尝试标准 BEDPE
            gt_df = pd.read_csv(gt_path, sep="\t", header=None)
        except Exception as e:
            logger.error(f"Failed to load gold standard: {e}")
            return pd.DataFrame()

        # 自动检测列数和格式
        if gt_df.shape[1] >= 6:
            gt_df.columns = list(gt_df.columns[:6]) + [f"col_{i}" for i in range(6, gt_df.shape[1])]
            gt_df = gt_df.rename(columns={0: "chrom1", 1: "start1", 2: "end1",
                                           3: "chrom2", 4: "start2", 5: "end2"})
        elif gt_df.shape[1] >= 4:
            gt_df = gt_df.rename(columns={0: "chrom1", 1: "start1",
                                           2: "chrom2", 3: "start2"})

        # chr 前缀自适应
        if "chrom1" in gt_df.columns:
            gt_df["chrom1"] = gt_df["chrom1"].astype(str)
            gt_df["chrom2"] = gt_df["chrom2"].astype(str)
            if not gt_df["chrom1"].iloc[0].startswith("chr"):
                gt_df["chrom1"] = "chr" + gt_df["chrom1"]
            if not gt_df["chrom2"].iloc[0].startswith("chr"):
                gt_df["chrom2"] = "chr" + gt_df["chrom2"]

            # 过滤指定染色体
            gt_df = gt_df[(gt_df["chrom1"] == chrom) & (gt_df["chrom2"] == chrom)]

        return gt_df

    def _match_loops(self, pred_df: pd.DataFrame,
                      gt_df: pd.DataFrame) -> tuple:
        """
        匹配预测 loop 和金标准 loop

        向量化 — numpy 距离矩阵替代逐行迭代。
        """
        if len(pred_df) == 0 or len(gt_df) == 0:
            return 0, set()

        p_start1 = pred_df["start1"].values.astype(np.float64)
        p_start2 = pred_df["start2"].values.astype(np.float64)
        g_start1 = gt_df["start1"].values.astype(np.float64)
        g_start2 = gt_df["start2"].values.astype(np.float64)

        tolerance_bp = self.tolerance * self.resolution

        # 距离矩阵 (n_pred × n_gt)
        dist1 = np.abs(p_start1[:, None] - g_start1[None, :])
        dist2 = np.abs(p_start2[:, None] - g_start2[None, :])

        # 匹配矩阵
        match_matrix = (dist1 <= tolerance_bp) & (dist2 <= tolerance_bp)

        # 贪心匹配: 每个 pred 最多匹配一个 gt
        tp = 0
        matched_gt_indices = set()
        for i in range(len(pred_df)):
            for j in range(len(gt_df)):
                if j in matched_gt_indices:
                    continue
                if match_matrix[i, j]:
                    tp += 1
                    matched_gt_indices.add(j)
                    break

        return tp, matched_gt_indices
