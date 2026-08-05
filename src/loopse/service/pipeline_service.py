import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("loopse")

from ..evaluator import LoopEvaluator
from ..evidence_profile import add_evidence_profile
from ..fusion_engine import FusionConfig, FusionEngine
from ..loop_detector import DetectorConfig as DetectorEngineConfig, LoopDetector
from ..manifold_denoise import ManifoldConfig, ManifoldDenoiseEngine
from ..multi_omics import MultiOmicsValidator
from ..repository.hic_repository import HiCRepository
from ..repository.run_artifact_repository import RunArtifactRepository
from ..schema.pipeline_schema import PipelineArtifacts, PipelineExecutionRequest, PipelineExecutionResult
from ..struct_entropy import StructEntropyConfig, StructEntropyEngine
from ..tensor_engine import TensorConfig, TensorEngine
from ..utils.apa import compute_apa
from ..visualizer import Visualizer
from .report_generator import ReportGenerator


class PipelineService:
    def __init__(self, project_root: str):
        self.project_root = Path(project_root)

    def execute(self, request: PipelineExecutionRequest) -> PipelineExecutionResult:
        start_time = time.time()
        output_dir = self._resolve_output_dir(request.output_dir)
        artifact_repository = RunArtifactRepository(str(output_dir))

        matrix, resolution, bin_offset = self._load_matrix(request)
        if request.resolution_override is not None:
            resolution = request.resolution_override

        se_result = self._run_struct_entropy(matrix, resolution, request)
        tads = se_result["tads"]
        tad_mask = se_result["tad_mask"]
        entropy_weight = se_result["entropy_weight"]

        tensor_result = self._run_tensor(matrix, tad_mask, resolution, request)
        m_tensor = tensor_result["reconstructed"]
        fit_score = tensor_result["fit_score"]
        sr_resolution = tensor_result["sr_resolution"]
        sr_quality = tensor_result.get("sr_quality", {"r_squared": 1.0, "snr_db": 100.0})

        m_manifold = self._run_manifold(m_tensor, tad_mask, tads, request)
        m_fusion = self._run_fusion(m_tensor, m_manifold, entropy_weight, tad_mask)

        # Save intermediate matrices for diagnostics
        try:
            np.save(str(output_dir / "matrix_raw.npy"), matrix)
            np.save(str(output_dir / "matrix_tensor.npy"), m_tensor)
            np.save(str(output_dir / "matrix_manifold.npy"), m_manifold)
            np.save(str(output_dir / "fusion_matrix.npy"), m_fusion)
            logger.info(f"Saved intermediate matrices to {output_dir}")
        except Exception as e:
            logger.warning(f"Failed to save intermediate matrices: {e}")

        loops_df, detector = self._run_detector(m_fusion, tads, sr_resolution, request, base_resolution=resolution, bin_offset=bin_offset, raw_matrix=matrix)
        validated_df = MultiOmicsValidator().validate(loops_df, chrom=request.chrom)
        validated_df = add_evidence_profile(validated_df, matrix, m_fusion, tads)

        gt_path = self._resolve_optional_path(request.gt_path)
        # SR-aware APA: scale window by resolution ratio so physical coverage stays constant
        apa_window = max(3, round(10 * resolution / sr_resolution)) if sr_resolution > 0 else 10
        apa_result = compute_apa(
            validated_df,
            m_fusion,
            resolution=sr_resolution,
            window=apa_window,
            bin_offset=bin_offset,
        )
        evaluation = None
        diagnostics = None
        hiccups_diagnostic = None
        if gt_path is not None and gt_path.exists():
            # SR-aware evaluator: tolerance in bp (100kb), resolution = sr_resolution
            tolerance_bp = 100000  # 100kb physical distance tolerance
            tolerance_bins = max(1, round(tolerance_bp / sr_resolution))
            evaluator = LoopEvaluator(tolerance=tolerance_bins, resolution=sr_resolution)
            evaluation = evaluator.evaluate(
                validated_df,
                str(gt_path),
                request.chrom,
                matrix_size_bins=matrix.shape[0],
                bin_offset=bin_offset,
            )
            diagnostics = evaluator.multi_tolerance_diagnostic(
                validated_df,
                str(gt_path),
                request.chrom,
                tolerances=[max(1, round(t / sr_resolution)) for t in [20000, 50000, 100000, 200000]],
                matrix_size_bins=matrix.shape[0],
                bin_offset=bin_offset,
            )
            if request.detector.hiccups_compatible_diagnostic:
                hiccups_diagnostic = self._write_hiccups_compatible_diagnostic(
                    validated_df,
                    gt_path,
                    output_dir,
                    request.chrom,
                    matrix.shape[0],
                    resolution,
                    bin_offset,
                    request.detector.hiccups_snap_tolerance_bp,
                )
                # HiCCUPS-style large-radius anchor snapping (separate output, does NOT modify validated_df)
                snap_radius = max(1, round(request.detector.hiccups_snap_tolerance_bp / resolution))
                hc_loops = detector.hiccups_style_refine(
                    validated_df, matrix, resolution=resolution,
                    bin_offset=bin_offset, radius=snap_radius,
                    fusion_matrix=m_fusion,
                )
                hc_csv = output_dir / "loops_hiccups_compatible.csv"
                hc_loops.to_csv(hc_csv, index=False)
                # Evaluate compatible loops separately
                hc_eval = None
                if gt_path is not None and gt_path.exists():
                    hc_eval = evaluator.evaluate(
                        hc_loops,
                        str(gt_path),
                        request.chrom,
                        matrix_size_bins=matrix.shape[0],
                        bin_offset=bin_offset,
                    )
                hiccups_diagnostic["compatible_loops_csv"] = str(hc_csv)
                hiccups_diagnostic["compatible_loops_count"] = int(len(hc_loops))
                hiccups_diagnostic["compatible_snap_radius_bins"] = int(snap_radius)
                if hc_eval is not None:
                    hiccups_diagnostic["compatible_precision"] = float(hc_eval["precision"])
                    hiccups_diagnostic["compatible_recall"] = float(hc_eval["recall"])
                    hiccups_diagnostic["compatible_f1"] = float(hc_eval["f1"])
                    hiccups_diagnostic["compatible_tp"] = int(hc_eval["tp"])
                    hiccups_diagnostic["compatible_in_range_f1"] = float(hc_eval.get("in_range_f1", 0))
                    hiccups_diagnostic["compatible_in_range_tp"] = int(hc_eval.get("in_range_tp", 0))
                logger.info(
                    f"HiCCUPS-compatible: {len(hc_loops)} loops, "
                    f"snap_radius={snap_radius}, "
                    f"F1={hiccups_diagnostic.get('compatible_f1', 'N/A')}, "
                    f"TP={hiccups_diagnostic.get('compatible_tp', 'N/A')}"
                )

        visualizer = Visualizer(output_dir=str(output_dir))
        pred_loops_for_plot = self._loops_for_plot(validated_df)
        gt_loops_for_plot = self._gt_loops_for_plot(gt_path, request.chrom, matrix.shape[0], resolution, bin_offset)

        # 加载 CTCF/ATAC 信号轨道
        ctcf_track = self._load_bigbed_track(
            self.project_root / "data" / "raw" / "GM12878_CTCF_peaks.bigBed",
            request.chrom, matrix.shape[0], resolution, bin_offset,
        )
        atac_track = self._load_bigbed_track(
            self.project_root / "data" / "raw" / "GM12878_DNase_peaks.bigBed",
            request.chrom, matrix.shape[0], resolution, bin_offset,
        )

        full_comparison_path = visualizer.plot_full_comparison(
            {
                "Raw": matrix,
                "Tensor": m_tensor,
                "Manifold": m_manifold,
                "Fusion": m_fusion,
            },
            loops=pred_loops_for_plot,
            chrom=request.chrom,
            resolution=resolution,
            bin_offset=bin_offset,
            apa_matrix=apa_result["apa_matrix"],
        )
        apa_path = visualizer.plot_apa_analysis(
            apa_result["apa_matrix"],
            apa_result["p2ll"],
            apa_result["z_score"],
            chrom=request.chrom,
        )
        sci_track_path = visualizer.plot_sci_track_fusion(
            m_fusion,
            loops=pred_loops_for_plot,
            tads=tads,
            ctcf_track=ctcf_track,
            atac_track=atac_track,
            chrom=request.chrom,
            resolution=resolution,
            bin_offset=bin_offset,
        )
        gt_comparison_path = None
        if gt_loops_for_plot:
            gt_comparison_path = visualizer.plot_gt_loop_comparison(
                m_fusion,
                pred_loops=pred_loops_for_plot,
                gt_loops=gt_loops_for_plot,
                chrom=request.chrom,
                resolution=resolution,
                bin_offset=bin_offset,
                tolerance_bp=100000,
            )
        local_evidence_path = visualizer.plot_top_loop_local_evidence(
            m_fusion,
            loops=pred_loops_for_plot,
            chrom=request.chrom,
            resolution=resolution,
            bin_offset=bin_offset,
        )

        summary_payload = {
            "chrom": request.chrom,
            "input_resolution": resolution,
            "matrix_size_bins": int(matrix.shape[0]),
            "tads_detected": int(len(tads)),
            "tensor_fit_score": float(fit_score),
            "tensor_sr_resolution": int(sr_resolution),
            "tensor_sr_r2": float(sr_quality["r_squared"]),
            "tensor_sr_snr_db": float(sr_quality["snr_db"]),
            "loops_detected": int(len(validated_df)),
            "apa_p2ll": float(apa_result["p2ll"]),
            "apa_z_score": float(apa_result["z_score"]),
            "gold_standard_path": str(gt_path) if gt_path is not None and gt_path.exists() else None,
        }

        # 自评估指标 (无需 GT)
        if len(validated_df) > 0:
            summary_payload.update({
                "score_median": float(validated_df["score"].median()),
                "score_mean": float(validated_df["score"].mean()),
                "od_ratio_median": float(validated_df["od_ratio"].median()),
                "donut_ratio_median": float(validated_df["donut_ratio"].median()),
                "apa_ratio_median": float(validated_df["apa_ratio"].median()),
                "distance_median_kb": float(validated_df["distance"].median() * resolution / 1000),
                "distance_mean_kb": float(validated_df["distance"].mean() * resolution / 1000),
            })
            if "evidence_tier" in validated_df.columns:
                evidence_counts = validated_df["evidence_tier"].value_counts().to_dict()
                summary_payload.update({
                    "evidence_high_count": int(evidence_counts.get("high", 0)),
                    "evidence_medium_count": int(evidence_counts.get("medium", 0)),
                    "evidence_low_count": int(evidence_counts.get("low", 0)),
                    "evidence_score_median": float(validated_df["evidence_score"].median()),
                })
        if evaluation is not None:
            summary_payload.update({
                "precision": float(evaluation["precision"]),
                "recall": float(evaluation["recall"]),
                "f1": float(evaluation["f1"]),
                "tp": int(evaluation["tp"]),
                "fp": int(evaluation["fp"]),
                "fn": int(evaluation["fn"]),
                "in_range_f1": float(evaluation["in_range_f1"]),
                "in_range_recall": float(evaluation["in_range_recall"]),
                "in_range_tp": int(evaluation["in_range_tp"]),
                "in_range_fn": int(evaluation["in_range_fn"]),
                "in_range_gt": int(evaluation["in_range_gt"]),
            })

        executive_summary_path = visualizer.plot_executive_summary({
            "raw_matrix": matrix,
            "fusion_matrix": m_fusion,
            "detection_matrix": m_fusion,
            **summary_payload,
        })

        metrics_payload = {
            "summary": summary_payload,
            "evaluation": evaluation,
            "multi_tolerance": diagnostics,
            "hiccups_compatible_diagnostic": hiccups_diagnostic,
        }

        artifacts = artifact_repository.save_loops(validated_df)
        artifacts = artifact_repository.with_metrics(artifacts, metrics_payload)
        artifacts = artifact_repository.with_visuals(
            artifacts,
            sci_full_comparison=full_comparison_path,
            apa_analysis=apa_path,
            executive_summary=executive_summary_path,
            sci_track_fusion=sci_track_path,
            gt_loop_comparison=gt_comparison_path,
            top_loop_local_evidence=local_evidence_path,
        )

        report_gen = ReportGenerator(str(output_dir))
        report_path = report_gen.generate(
            PipelineExecutionResult(
                output_dir=str(output_dir),
                elapsed=0,
                loops_detected=len(validated_df),
                metrics=metrics_payload,
                artifacts=artifacts,
            ),
            chrom=request.chrom,
            resolution=resolution,
            config=request.model_dump(),
        )
        artifacts.report_html = report_path

        elapsed = time.time() - start_time
        return PipelineExecutionResult(
            output_dir=str(output_dir),
            elapsed=elapsed,
            loops_detected=len(validated_df),
            metrics=metrics_payload,
            artifacts=artifacts,
        )

    def _load_matrix(self, request: PipelineExecutionRequest) -> Tuple[np.ndarray, int]:
        repository = HiCRepository(
            request.cool_path, resolution=request.resolution_override
        ).load()
        return repository.get_matrix(request.chrom, balance=False, downsample=request.downsample)

    def _run_struct_entropy(self, matrix: np.ndarray, resolution: int, request: PipelineExecutionRequest) -> Dict:
        engine = StructEntropyEngine(
            StructEntropyConfig(
                max_levels=request.struct_entropy.max_levels,
                inter_tad_weight=request.struct_entropy.inter_tad_weight,
                min_tad_size=request.struct_entropy.min_tad_size,
                entropy_threshold=request.struct_entropy.entropy_threshold,
                auto_best_bin=request.struct_entropy.auto_best_bin,
            )
        )
        return engine.run(matrix, resolution)

    def _run_tensor(self, matrix: np.ndarray, tad_mask: np.ndarray, resolution: int, request: PipelineExecutionRequest) -> Dict:
        engine = TensorEngine(
            TensorConfig(
                rank=request.tensor.rank,
                n_replicas=request.data.n_replicas,
                target_res=request.tensor.target_res,
                min_sr_fit_score=request.tensor.min_sr_fit_score,
                high_conf_sr_fit_score=request.tensor.high_conf_sr_fit_score,
                min_sr_r2=request.tensor.min_sr_r2,
                min_sr_snr_db=request.tensor.min_sr_snr_db,
                small_matrix_full_sr_min_bins=request.tensor.small_matrix_full_sr_min_bins,
                seed=request.data.seed,
                normalize=request.data.normalize,
            )
        )
        return engine.run(matrix, tad_mask, resolution)

    def _run_manifold(self, matrix: np.ndarray, tad_mask: np.ndarray, tads: list, request: PipelineExecutionRequest) -> np.ndarray:
        engine = ManifoldDenoiseEngine(
            ManifoldConfig(
                n_pca_components=request.manifold.n_pca_components,
                n_embed_components=request.manifold.n_embed_components,
                n_neighbors=request.manifold.n_neighbors,
                rsvd_q=request.manifold.rsvd_q,
                rsvd_p=request.manifold.rsvd_p,
                alpha=request.manifold.alpha,
                tad_size_threshold=request.manifold.tad_size_threshold,
            )
        )
        return engine.run(matrix, tad_mask, tads)["denoised"]

    def _run_fusion(
        self,
        m_tensor: np.ndarray,
        m_manifold: np.ndarray,
        entropy_weight: np.ndarray,
        tad_mask: np.ndarray,
    ) -> np.ndarray:
        return FusionEngine(FusionConfig()).run(m_tensor, m_manifold, entropy_weight, tad_mask)["fused_matrix"]

    def _run_detector(self, matrix: np.ndarray, tads: list, resolution: int,
                      request: PipelineExecutionRequest, base_resolution: int = 10000,
                      bin_offset: int = 0, raw_matrix: Optional[np.ndarray] = None) -> pd.DataFrame:
        # SR-aware: scale bin-based thresholds by physical distance
        # All config defaults are tuned for 10kb bins; when SR changes resolution,
        # we rescale so the same physical distances are covered.
        scale = base_resolution / resolution if resolution > 0 else 1.0

        def _scale_bin(val: int) -> int:
            return max(1, round(val * scale))

        config = DetectorEngineConfig(
            fdr_threshold=request.fdr_override or request.detector.fdr_threshold,
            threshold_sigma=request.detector.threshold_sigma,
            alpha_nb=request.detector.alpha_nb,
            min_dist=_scale_bin(request.detector.min_dist),
            scaling_factor=request.detector.scaling_factor,
            od_ratio_floor=request.detector.od_ratio_floor,
            od_ratio_short_range=request.detector.od_ratio_short_range,
            short_range_threshold=_scale_bin(request.detector.short_range_threshold),
            donut_w_size=_scale_bin(request.detector.donut_w_size),
            donut_hollow=_scale_bin(request.detector.donut_hollow),
            donut_strict_floor=request.detector.donut_strict_floor,
            score_floor=request.detector.score_floor,
            apa_floor=request.detector.apa_floor,
            nms_radius=_scale_bin(request.detector.nms_radius),
            min_loop_distance=_scale_bin(request.detector.min_loop_distance),
            signal_floor=request.detector.signal_floor,
            adaptive_strict_filter=request.detector.adaptive_strict_filter,
            strict_filter_min_bins=request.detector.strict_filter_min_bins,
            strict_filter_min_candidates=request.detector.strict_filter_min_candidates,
            strict_donut_floor=request.detector.strict_donut_floor,
            strict_apa_floor=request.detector.strict_apa_floor,
            anchor_refine_radius=request.detector.anchor_refine_radius,
            use_raw_for_candidates=getattr(request.detector, "use_raw_for_candidates", False),
            enable_4kernel_filter=getattr(request.detector, "enable_4kernel_filter", False),
            four_kernel_min_ratio=getattr(request.detector, "four_kernel_min_ratio", 1.0),
            four_kernel_w=getattr(request.detector, "four_kernel_w", 9),
            four_kernel_hollow=getattr(request.detector, "four_kernel_hollow", 3),
        )
        logger.info(
            f"SR-aware detector: base={base_resolution}bp, actual={resolution}bp, "
            f"scale={scale:.1f}x, short_range={config.short_range_threshold}bins, "
            f"donut_w={config.donut_w_size}, nms_r={config.nms_radius}"
        )
        detector = LoopDetector(config)
        # pass raw_matrix for anchor snap (HiCCUPS-style alignment)
        loops_df = detector.run(matrix, tads, resolution, bin_offset=bin_offset, chrom=request.chrom, raw_matrix=raw_matrix)
        # refine on raw matrix; aligns anchors to true Hi-C signal
        refine_target = raw_matrix if raw_matrix is not None else matrix
        refined = detector.refine_anchors(loops_df, refine_target, resolution, bin_offset=bin_offset)
        return refined, detector

    def _resolve_output_dir(self, output_dir: Optional[str]) -> Path:
        if not output_dir:
            from datetime import datetime
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            return self.project_root / "data" / "results" / f"run_{ts}"
        path = Path(output_dir)
        if not path.is_absolute():
            path = self.project_root / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _resolve_optional_path(self, path_str: Optional[str]) -> Optional[Path]:
        if not path_str:
            return None
        path = Path(path_str)
        if not path.is_absolute():
            path = self.project_root / path
        return path

    def _loops_for_plot(self, df: pd.DataFrame) -> list:
        if len(df) == 0:
            return []
        required = ["start1", "end1", "start2", "end2"]
        if not all(col in df.columns for col in required):
            return []
        columns = required + (["score"] if "score" in df.columns else [])
        plot_df = df.sort_values("score", ascending=False) if "score" in df.columns else df
        return list(plot_df[columns].itertuples(index=False, name=None))

    def _gt_loops_for_plot(self, gt_path: Optional[Path], chrom: str,
                           matrix_size_bins: int, resolution: int,
                           bin_offset: int) -> list:
        if gt_path is None or not gt_path.exists():
            return []
        try:
            gt_df = pd.read_csv(
                gt_path,
                sep="\t",
                header=None,
                names=["chrom1", "start1", "end1", "chrom2", "start2", "end2"],
                usecols=list(range(6)),
            )
        except Exception:
            return []
        min_coord = bin_offset
        max_coord = bin_offset + matrix_size_bins * resolution
        gt_df = gt_df[
            (gt_df["chrom1"] == chrom)
            & (gt_df["chrom2"] == chrom)
            & (gt_df["start1"] >= min_coord)
            & (gt_df["start2"] >= min_coord)
            & (gt_df["start1"] < max_coord)
            & (gt_df["start2"] < max_coord)
        ].copy()
        required = ["start1", "end1", "start2", "end2"]
        return list(gt_df[required].itertuples(index=False, name=None))

    def _write_hiccups_compatible_diagnostic(self, pred_df: pd.DataFrame,
                                             gt_path: Path,
                                             output_dir: Path,
                                             chrom: str,
                                             matrix_size_bins: int,
                                             resolution: int,
                                             bin_offset: int,
                                             tolerance_bp: int) -> Dict:
        gt_loops = self._gt_loops_for_plot(gt_path, chrom, matrix_size_bins, resolution, bin_offset)
        rows = []
        if len(pred_df) == 0 or not gt_loops:
            return {"path": None, "matched": 0, "total": int(len(pred_df)), "match_rate": 0.0}

        for _, pred in pred_df.iterrows():
            p1 = (float(pred["start1"]) + float(pred["end1"])) / 2
            p2 = (float(pred["start2"]) + float(pred["end2"])) / 2
            best = None
            best_dist = None
            for gt in gt_loops:
                g1 = (gt[0] + gt[1]) / 2
                g2 = (gt[2] + gt[3]) / 2
                d1 = abs(p1 - g1)
                d2 = abs(p2 - g2)
                dist = max(d1, d2)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best = (g1, g2, d1, d2)
            matched = best_dist is not None and best_dist <= tolerance_bp
            rows.append({
                "pred_start1": int(pred["start1"]),
                "pred_start2": int(pred["start2"]),
                "score": float(pred["score"]) if "score" in pred else 0.0,
                "nearest_gt_center1": int(best[0]) if best else None,
                "nearest_gt_center2": int(best[1]) if best else None,
                "delta1_bp": int(best[2]) if best else None,
                "delta2_bp": int(best[3]) if best else None,
                "chebyshev_delta_bp": int(best_dist) if best_dist is not None else None,
                "matched_at_tolerance": bool(matched),
            })

        diag_df = pd.DataFrame(rows).sort_values("chebyshev_delta_bp")
        out_path = output_dir / "hiccups_compatible_diagnostic.csv"
        diag_df.to_csv(out_path, index=False)
        matched_count = int(diag_df["matched_at_tolerance"].sum())
        return {
            "path": str(out_path),
            "tolerance_bp": int(tolerance_bp),
            "matched": matched_count,
            "total": int(len(diag_df)),
            "match_rate": float(matched_count / len(diag_df)) if len(diag_df) else 0.0,
            "median_delta_bp": float(diag_df["chebyshev_delta_bp"].median()) if len(diag_df) else None,
            "p25_delta_bp": float(diag_df["chebyshev_delta_bp"].quantile(0.25)) if len(diag_df) else None,
            "p75_delta_bp": float(diag_df["chebyshev_delta_bp"].quantile(0.75)) if len(diag_df) else None,
        }

    def _load_bigbed_track(self, bigbed_path: Path, chrom: str,
                            n_bins: int, resolution: int,
                            bin_offset: int = 0) -> Optional[np.ndarray]:
        """
        从 bigBed 文件加载 1D 信号轨道

        返回长度为 n_bins 的数组，每个 bin 的值为该区域内的 peak 覆盖度
        如果无法读取则返回 None（优雅降级）
        """
        if not bigbed_path.exists():
            logger.debug(f"bigBed not found: {bigbed_path}")
            return None

        # 方法1: 纯 Python bigBed 解析器（无外部依赖）
        try:
            from ..utils.bigbed_reader import bigbed_to_signal
            track = bigbed_to_signal(str(bigbed_path), chrom, n_bins, resolution, bin_offset)
            if track is not None:
                return track
        except Exception as e:
            logger.debug(f"Pure Python bigBed reader failed for {bigbed_path.name}: {e}")

        # 方法2: pyBigWig 库
        try:
            import pyBigWig
            bb = pyBigWig.open(str(bigbed_path))
            if chrom not in bb.chroms():
                logger.debug(f"chrom {chrom} not in bigBed {bigbed_path.name}")
                bb.close()
                return None

            chrom_size = bb.chroms()[chrom]
            track = np.zeros(n_bins, dtype=np.float64)

            for i in range(n_bins):
                start = bin_offset + i * resolution
                end = min(start + resolution, chrom_size)
                if start >= chrom_size:
                    continue
                try:
                    val = bb.stats(chrom, start, end, type="mean")
                    track[i] = val[0] if val and val[0] is not None else 0.0
                except Exception:
                    continue

            bb.close()
            if track.max() > 0:
                track = track / track.max()
            logger.info(f"Loaded bigBed track (pyBigWig): {bigbed_path.name}, chrom={chrom}, max={track.max():.3f}")
            return track

        except ImportError:
            pass

        # 方法3: bigBedToBed 命令行
        import subprocess
        import tempfile
        try:
            with tempfile.NamedTemporaryFile(suffix=".bed", delete=False,
                                              dir=str(self.project_root / "data" / "results")) as tmp:
                tmp_bed = tmp.name
            result = subprocess.run(
                ["bigBedToBed", str(bigbed_path), tmp_bed],
                capture_output=True, timeout=30,
            )
            if result.returncode != 0:
                return None

            bed_df = pd.read_csv(tmp_bed, sep="\t", header=None,
                                  usecols=[0, 1, 2], names=["chrom", "start", "end"])
            bed_df = bed_df[bed_df["chrom"] == chrom]

            track = np.zeros(n_bins, dtype=np.float64)
            for _, row in bed_df.iterrows():
                bin_start = int((row["start"] - bin_offset) / resolution)
                bin_end = int((row["end"] - bin_offset) / resolution)
                for b in range(max(0, bin_start), min(n_bins, bin_end + 1)):
                    track[b] += 1.0

            Path(tmp_bed).unlink(missing_ok=True)
            if track.max() > 0:
                track = track / track.max()
            logger.info(f"Loaded bigBed track (bigBedToBed): {bigbed_path.name}, max={track.max():.3f}")
            return track

        except Exception:
            return None
