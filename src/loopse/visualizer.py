"""
Visualizer — LoopSE 可视化引擎

核心功能:
1. 2×3 布局全景对比图 (原始/张量/流形/融合/检测/多组学)
2. APA 聚合峰值分析图
3. 执行摘要图
4. Sci-Track 多轨对齐图 (融合矩阵 + CTCF + ATAC + loop 弧线)
5. 对比度自适应热图 (稀疏矩阵不惨白)
"""

import numpy as np
from typing import Dict, Optional, List
from pathlib import Path
import logging
import pandas as pd

logger = logging.getLogger("loopse")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Arc
from matplotlib.collections import PatchCollection


class Visualizer:
    """LoopSE 可视化引擎"""

    def __init__(self, output_dir: str = "data/results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_full_comparison(self, matrices: Dict[str, np.ndarray],
                              loops: Optional[np.ndarray] = None,
                              chrom: str = "chr21",
                              resolution: int = 10000,
                              bin_offset: int = 0,
                              apa_matrix: Optional[np.ndarray] = None) -> str:
        """
        2×3 布局全景对比图

        Panels: 原始 | 张量重建 | 流形降噪 | 融合 | 检测 | 多组学
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        for idx, (name, matrix) in enumerate(matrices.items()):
            ax = axes[idx // 3, idx % 3]
            self._plot_heatmap(ax, matrix, title=name)

        if "Fusion" in matrices:
            ax = axes[1, 1]
            self._plot_heatmap(ax, matrices["Fusion"], title="Detected Loops")
            self._overlay_loop_points(ax, loops, resolution, bin_offset)

        if apa_matrix is not None:
            ax = axes[1, 2]
            self._plot_heatmap(ax, apa_matrix, title="APA Matrix")
        else:
            axes[1, 2].axis("off")

        # 在检测面板上叠加 loop 弧线
        if loops is not None and len(loops) > 0:
            self._overlay_loop_points(axes[1, 1], loops, resolution, bin_offset)

        fig.suptitle(f"LoopSE Full Comparison — {chrom} @ {resolution//1000}kb",
                     fontsize=14)
        plt.tight_layout()

        out_path = self.output_dir / "sci_full_comparison.png"
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved full comparison: {out_path}")
        return str(out_path)

    def plot_apa_analysis(self, apa_matrix: np.ndarray,
                           p2ll: float, z_score: float,
                           chrom: str = "chr21") -> str:
        """
        APA 聚合峰值分析图

        显示 APA 矩阵热图和关键指标
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # APA 热图
        ax = axes[0]
        self._plot_heatmap(ax, apa_matrix, title="APA Matrix")

        # 指标摘要
        ax = axes[1]
        ax.axis('off')
        metrics_text = (
            f"APA Quality Metrics\n"
            f"━━━━━━━━━━━━━━━━━━\n\n"
            f"P2LL:  {p2ll:.2f}\n\n"
            f"Z-score:  {z_score:.2f}\n\n"
            f"Chrom:  {chrom}\n\n"
            f"Interpretation:\n"
            f"  P2LL > 2: significant enrichment\n"
            f"  Z-score > 3: statistically significant"
        )
        ax.text(0.1, 0.5, metrics_text, fontsize=12,
                verticalalignment='center', fontfamily='monospace',
                transform=ax.transAxes)

        fig.suptitle("Aggregate Peak Analysis", fontsize=14)
        plt.tight_layout()

        out_path = self.output_dir / "apa_analysis_final.png"
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved APA analysis: {out_path}")
        return str(out_path)

    def plot_executive_summary(self, results: Dict) -> str:
        """
        执行摘要图

        展示管线各阶段的输出和关键指标
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 原始矩阵
        if "raw_matrix" in results:
            self._plot_heatmap(axes[0, 0], results["raw_matrix"],
                               title="Raw Matrix")

        # 融合矩阵
        if "fusion_matrix" in results:
            self._plot_heatmap(axes[0, 1], results["fusion_matrix"],
                               title="Fusion Matrix")

        # 检测结果
        if "detection_matrix" in results:
            self._plot_heatmap(axes[1, 0], results["detection_matrix"],
                               title="Detection Results")

        # 指标摘要
        ax = axes[1, 1]
        ax.axis('off')
        summary_lines = ["Executive Summary", "━" * 30]
        for key, val in results.items():
            if isinstance(val, (int, float, str)):
                summary_lines.append(f"{key}: {val}")
        ax.text(0.1, 0.5, "\n".join(summary_lines), fontsize=10,
                verticalalignment='center', fontfamily='monospace',
                transform=ax.transAxes)

        fig.suptitle("LoopSE Executive Summary", fontsize=14)
        plt.tight_layout()

        out_path = self.output_dir / "executive_summary.png"
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved executive summary: {out_path}")
        return str(out_path)

    def plot_sci_track_fusion(self, fusion_matrix: np.ndarray,
                               loops: Optional[List] = None,
                               tads: Optional[List] = None,
                               ctcf_track: Optional[np.ndarray] = None,
                               atac_track: Optional[np.ndarray] = None,
                               chrom: str = "chr21",
                               resolution: int = 10000,
                               bin_offset: int = 0) -> str:
        """
        Sci-Track 多轨对齐图

        从上到下: 融合矩阵热图, CTCF ChIP-seq, ATAC-seq, loop 弧线
        """
        n = fusion_matrix.shape[0]
        n_tracks = 2 + (1 if ctcf_track is not None else 0) + (1 if atac_track is not None else 0)

        fig, axes = plt.subplots(n_tracks, 1, figsize=(16, 4 * n_tracks),
                                  gridspec_kw={'height_ratios': [3] + [1] * (n_tracks - 1)})

        if n_tracks == 1:
            axes = [axes]

        # 融合矩阵热图
        self._plot_heatmap(axes[0], fusion_matrix, title="Fusion Matrix")

        self._overlay_loop_points(axes[0], loops, resolution, bin_offset)

        track_idx = 1

        # CTCF track
        if ctcf_track is not None:
            ax = axes[track_idx]
            positions = (np.arange(len(ctcf_track)) * resolution + bin_offset) / 1e6
            ax.fill_between(positions, ctcf_track, alpha=0.6, color='blue')
            ax.set_ylabel("CTCF")
            ax.set_xlim(bin_offset / 1e6, (bin_offset + n * resolution) / 1e6)
            track_idx += 1

        # ATAC track
        if atac_track is not None:
            ax = axes[track_idx]
            positions = (np.arange(len(atac_track)) * resolution + bin_offset) / 1e6
            ax.fill_between(positions, atac_track, alpha=0.6, color='green')
            ax.set_ylabel("ATAC")
            ax.set_xlim(bin_offset / 1e6, (bin_offset + n * resolution) / 1e6)
            track_idx += 1

        ax = axes[track_idx]
        genome_mb = (np.arange(n) * resolution + bin_offset) / 1e6
        ax.set_xlim(bin_offset / 1e6, (bin_offset + n * resolution) / 1e6)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Loops")
        ax.set_yticks([])
        if loops is not None:
            for loop in loops[:40]:
                if isinstance(loop, (list, tuple)) and len(loop) >= 4:
                    start1, end1, start2, end2 = loop[:4]
                    score = float(loop[4]) if len(loop) >= 5 else 1.0
                    x1 = ((start1 + end1) / 2) / 1e6
                    x2 = ((start2 + end2) / 2) / 1e6
                    x_min = bin_offset / 1e6
                    x_max = (bin_offset + n * resolution) / 1e6
                    if x_min <= x1 <= x_max and x_min <= x2 <= x_max:
                        width = abs(x2 - x1)
                        arc = Arc(((x1 + x2) / 2, 0), width, 1.6 * min(1.0, max(width, 0.02)),
                                  angle=0, theta1=0, theta2=180,
                                  color="#d62728", linewidth=min(2.4, 0.7 + score / 35),
                                  alpha=min(0.9, 0.35 + score / 90))
                        ax.add_patch(arc)
        if tads is not None:
            for tad in tads:
                if isinstance(tad, (list, tuple)) and len(tad) >= 2:
                    for boundary in [tad[0], tad[1]]:
                        x = (boundary * resolution + bin_offset) / 1e6
                        x_min = bin_offset / 1e6
                        x_max = (bin_offset + n * resolution) / 1e6
                        if x_min <= x <= x_max:
                            ax.axvline(x, color="#1f77b4", linewidth=0.6, alpha=0.35)

        # X 轴标签
        axes[-1].set_xlabel("Genomic Position (Mb)")

        fig.suptitle(f"LoopSE Sci-Track — {chrom}", fontsize=14)
        plt.tight_layout()

        out_path = self.output_dir / "sci_track_fusion.png"
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved sci-track fusion: {out_path}")
        return str(out_path)

    def plot_gt_loop_comparison(self, matrix: np.ndarray,
                                pred_loops: Optional[List] = None,
                                gt_loops: Optional[List] = None,
                                chrom: str = "chr21",
                                resolution: int = 10000,
                                bin_offset: int = 0,
                                tolerance_bp: int = 100000) -> str:
        n = matrix.shape[0]
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        self._plot_heatmap(axes[0], matrix, title="Predicted Loops")
        self._overlay_loop_points(axes[0], pred_loops, resolution, bin_offset)
        self._plot_heatmap(axes[1], matrix, title=f"Prediction vs HiCCUPS GT ({tolerance_bp//1000}kb)")

        matched_pred = set()
        matched_gt = set()
        pred_loops = pred_loops or []
        gt_loops = gt_loops or []
        for pi, pred in enumerate(pred_loops):
            if len(pred) < 4:
                continue
            p1 = (pred[0] + pred[1]) / 2
            p2 = (pred[2] + pred[3]) / 2
            for gi, gt in enumerate(gt_loops):
                if len(gt) < 4:
                    continue
                g1 = (gt[0] + gt[1]) / 2
                g2 = (gt[2] + gt[3]) / 2
                if abs(p1 - g1) <= tolerance_bp and abs(p2 - g2) <= tolerance_bp:
                    matched_pred.add(pi)
                    matched_gt.add(gi)
                    break

        self._overlay_colored_loops(axes[1], pred_loops, resolution, bin_offset, "#2563eb", "Pred", matched_pred)
        self._overlay_colored_loops(axes[1], gt_loops, resolution, bin_offset, "#22c55e", "GT", matched_gt, marker="s")
        axes[1].legend(loc="upper right", fontsize=8)
        fig.suptitle(f"LoopSE vs HiCCUPS — {chrom}", fontsize=14)
        plt.tight_layout()

        out_path = self.output_dir / "gt_loop_comparison.png"
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved GT loop comparison: {out_path}")
        return str(out_path)

    def plot_top_loop_local_evidence(self, matrix: np.ndarray,
                                     loops: Optional[List] = None,
                                     chrom: str = "chr21",
                                     resolution: int = 10000,
                                     bin_offset: int = 0,
                                     window: int = 20,
                                     top_n: int = 6) -> str:
        loops = list(loops or [])[:top_n]
        if len(loops) == 0:
            return ""

        cols = 3
        rows = int(np.ceil(len(loops) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
        axes = np.asarray(axes).reshape(-1)
        n = matrix.shape[0]

        for ax, loop in zip(axes, loops):
            start1, end1, start2, end2 = loop[:4]
            score = float(loop[4]) if len(loop) >= 5 else 1.0
            i = int(round((((start1 + end1) / 2) - bin_offset) / resolution))
            j = int(round((((start2 + end2) / 2) - bin_offset) / resolution))
            i0, i1 = max(0, i - window), min(n, i + window + 1)
            j0, j1 = max(0, j - window), min(n, j + window + 1)
            patch = matrix[i0:i1, j0:j1]
            self._plot_heatmap(ax, patch, title=f"{chrom}:{start1/1e6:.2f}-{start2/1e6:.2f}Mb | score={score:.1f}")
            ax.scatter(j - j0, i - i0, s=120, facecolors='none', edgecolors='#00bcd4', linewidths=2.0)
            ax.axhline(i - i0, color="#00bcd4", linewidth=0.7, alpha=0.55)
            ax.axvline(j - j0, color="#00bcd4", linewidth=0.7, alpha=0.55)

        for ax in axes[len(loops):]:
            ax.axis("off")

        fig.suptitle("Top Loop Local Evidence", fontsize=14)
        plt.tight_layout()
        out_path = self.output_dir / "top_loop_local_evidence.png"
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved top loop local evidence: {out_path}")
        return str(out_path)

    def _overlay_loop_points(self, ax, loops: Optional[List],
                             resolution: int, bin_offset: int = 0):
        if loops is None:
            return
        for loop in loops:
            if isinstance(loop, (list, tuple)) and len(loop) >= 4:
                start1, end1, start2, end2 = loop[:4]
                score = float(loop[4]) if len(loop) >= 5 else 1.0
                center1 = (((start1 + end1) / 2) - bin_offset) / resolution
                center2 = (((start2 + end2) / 2) - bin_offset) / resolution
                size = min(54, max(14, 10 + score * 1.2))
                alpha = min(0.95, max(0.35, 0.35 + score / 80))
                ax.scatter(center2, center1, s=size, facecolors='none',
                           edgecolors='#0066ff', linewidths=1.1, alpha=alpha)
                ax.scatter(center1, center2, s=size, facecolors='none',
                           edgecolors='#0066ff', linewidths=1.1, alpha=alpha)

    def _overlay_colored_loops(self, ax, loops: Optional[List],
                               resolution: int, bin_offset: int,
                               color: str, label: str,
                               matched: Optional[set] = None,
                               marker: str = "o"):
        if loops is None:
            return
        matched = matched or set()
        label_used = False
        for idx, loop in enumerate(loops):
            if isinstance(loop, (list, tuple)) and len(loop) >= 4:
                start1, end1, start2, end2 = loop[:4]
                center1 = (((start1 + end1) / 2) - bin_offset) / resolution
                center2 = (((start2 + end2) / 2) - bin_offset) / resolution
                edge = "#a855f7" if idx in matched else color
                size = 68 if idx in matched else 34
                ax.scatter(center2, center1, s=size, facecolors='none',
                           edgecolors=edge, marker=marker, linewidths=1.5,
                           alpha=0.9, label=label if not label_used else None)
                label_used = True

    def _plot_heatmap(self, ax, matrix: np.ndarray, title: str = ""):
        """
        对比度自适应热图

        使用百分位归一化而非线性归一化，稀疏矩阵下不再惨白。
        """
        # 百分位归一化 (防止极端值和稀疏矩阵导致惨白)
        plot_matrix = np.asarray(matrix, dtype=float)
        max_display = 1200
        if plot_matrix.shape[0] > max_display or plot_matrix.shape[1] > max_display:
            step = int(np.ceil(max(plot_matrix.shape) / max_display))
            plot_matrix = plot_matrix[::step, ::step]

        plot_matrix = np.log1p(np.maximum(plot_matrix, 0))
        nonzero = plot_matrix[plot_matrix > 0]
        if len(nonzero) == 0:
            ax.imshow(np.zeros_like(plot_matrix), cmap='Reds', aspect='equal')
            ax.set_title(title)
            return

        # 自适应对比度——区分稀疏矩阵与稠密重建矩阵
        # 稀疏矩阵(Raw)有大量真实零值，vmin=0 让零值显白、非零信号铺满色阶；
        # 稠密矩阵(Tensor/Fusion)零值已被填充为背景信号，若仍用 vmin=0 会导致
        # 全部数据挤在中高色段、结构糊成一片，故改用低百分位拉伸对比度。
        zero_frac = 1.0 - (len(nonzero) / plot_matrix.size)
        if zero_frac > 0.3:
            vmin = 0
            vmax = np.percentile(nonzero, 99)
        else:
            vmin = np.percentile(nonzero, 2)
            vmax = np.percentile(nonzero, 98)
        if vmax <= vmin:
            vmax = vmin + 1e-6

        # 科学级 Hi-C colormap — 零值=白/浅色，高值=深红/黑
        # 低信号区域清晰可辨，避免暗色主题下的大面积空白
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list(
            'loopse_hic',
            [(0, '#f7fbff'),    # 白色 (零值/无信号)
             (0.05, '#deebf7'), # 极浅蓝
             (0.15, '#9ecae1'), # 浅蓝
             (0.3, '#4292c6'),  # 中蓝
             (0.45, '#fdae6b'), # 橙色过渡
             (0.6, '#e6550d'),  # 深橙
             (0.8, '#a63603'),  # 棕红
             (1.0, '#67000d'),  # 深红/黑 (最高信号)
            ],
        )

        im = ax.imshow(
            plot_matrix,
            cmap=cmap,
            aspect='equal',
            interpolation='none',
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title)
        plt.colorbar(im, ax=ax, shrink=0.8)
