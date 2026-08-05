#!/usr/bin/env python
"""
LoopSE Pipeline Runner — 主管线运行脚本

用法:
    python scripts/run_pipeline.py --cool data/raw/chr21_10kb_200bins.cool --chrom chr21 --downsample 0.2
    python scripts/run_pipeline.py --cool data/raw/xxx.cool --chrom chr21 --gt data/raw/gold_standard.bedpe

流程 (PipelineService.execute):
    1. 数据加载与归一化 (HiCRepository)
    2. TAD 结构识别 (StructEntropyEngine → tad_mask + entropy_weight)
    3. 张量超分重建 (TensorEngine → M_tensor + fit_score + SR)
    4. 流形降噪增强 (ManifoldDenoiseEngine → M_manifold)
    5. 信号融合 (FusionEngine → M_fusion)
    6. Loop 检测 (LoopDetector, NB+FDR → loops_df)
    7. 多组学验证 (MultiOmicsValidator → validated_df)
    8. APA 评估 + 金标准评估 (LoopEvaluator)
    9. 可视化 + 报告生成
"""

import argparse
import sys
import logging
from pathlib import Path

# 添加项目根目录到 path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from loopse.schema.pipeline_schema import PipelineExecutionRequest
from loopse.service.pipeline_service import PipelineService
from loopse.utils.config_loader import load_config

logger = logging.getLogger("loopse")


def parse_args():
    parser = argparse.ArgumentParser(description="LoopSE Pipeline Runner")
    parser.add_argument("--cool", type=str, required=True,
                        help="Path to .cool Hi-C file")
    parser.add_argument("--chrom", type=str, default="chr21",
                        help="Chromosome to analyze")
    parser.add_argument("--downsample", type=float, default=0.0,
                        help="Downsample rate (0=no downsample, 0.2=20%%)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config YAML file")
    parser.add_argument("--fdr", type=float, default=None,
                        help="Override FDR threshold")
    parser.add_argument("--resolution", type=int, default=None,
                        help="Override resolution (bp)")
    parser.add_argument("--gt", type=str, default=None,
                        help="Path to gold-standard BEDPE file")
    parser.add_argument("--target-res", type=int, default=None,
                        help="Override tensor SR target resolution (bp)")
    parser.add_argument("--rank", type=int, default=None,
                        help="Override tensor CP rank (0=auto)")
    parser.add_argument("--hiccups-diagnostic", action="store_true",
                        help="Write benchmark-only HiCCUPS-compatible nearest-anchor diagnostic")
    parser.add_argument("--hiccups-snap-tolerance", type=int, default=None,
                        help="Tolerance in bp for HiCCUPS-compatible diagnostic")
    return parser.parse_args()


def run_pipeline(args):
    """运行完整的 LoopSE 管线"""
    config = load_config(args.config) if args.config else load_config()

    # 注入 CLI 覆盖参数到 config
    if args.target_res is not None:
        config.setdefault("tensor", {})["target_res"] = args.target_res
    if args.rank is not None:
        config.setdefault("tensor", {})["rank"] = args.rank
    if args.hiccups_diagnostic:
        config.setdefault("detector", {})["hiccups_compatible_diagnostic"] = True
    if args.hiccups_snap_tolerance is not None:
        config.setdefault("detector", {})["hiccups_snap_tolerance_bp"] = args.hiccups_snap_tolerance

    request = PipelineExecutionRequest.from_config(
        config,
        cool_path=args.cool,
        chrom=args.chrom,
        downsample=args.downsample,
        output_dir=args.output,
        gt_path=args.gt,
        resolution_override=args.resolution,
        fdr_override=args.fdr,
    )
    result = PipelineService(str(PROJECT_ROOT)).execute(request)

    # 关键指标输出
    summary = result.metrics.get("summary", {})
    logger.info("=" * 60)
    logger.info("LoopSE Pipeline Complete")
    logger.info(f"  Elapsed     : {result.elapsed:.1f}s")
    logger.info(f"  Output      : {result.output_dir}")
    logger.info(f"  Loops       : {result.loops_detected}")
    logger.info(f"  TADs        : {summary.get('tads_detected', 'N/A')}")
    logger.info(f"  Tensor fit  : {summary.get('tensor_fit_score', 'N/A'):.1f}%"
                if isinstance(summary.get('tensor_fit_score'), (int, float)) else f"  Tensor fit  : {summary.get('tensor_fit_score', 'N/A')}")
    logger.info(f"  SR res      : {summary.get('tensor_sr_resolution', 'N/A')}bp")
    logger.info(f"  APA P2LL    : {summary.get('apa_p2ll', 'N/A'):.2f}"
                if isinstance(summary.get('apa_p2ll'), (int, float)) else f"  APA P2LL    : {summary.get('apa_p2ll', 'N/A')}")
    logger.info(f"  APA Z-score : {summary.get('apa_z_score', 'N/A'):.2f}"
                if isinstance(summary.get('apa_z_score'), (int, float)) else f"  APA Z-score : {summary.get('apa_z_score', 'N/A')}")
    if "precision" in summary:
        logger.info(f"  Precision   : {summary['precision']:.3f}")
        logger.info(f"  Recall      : {summary['recall']:.3f}")
        logger.info(f"  F1          : {summary['f1']:.3f}")
    logger.info("=" * 60)

    return {
        "loops": result.loops_detected,
        "metrics": result.metrics,
        "artifacts": result.artifacts.model_dump(),
        "output_dir": result.output_dir,
        "elapsed": result.elapsed,
    }


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    args = parse_args()
    try:
        run_pipeline(args)
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
