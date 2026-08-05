import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from ..schema.pipeline_schema import PipelineArtifacts


class RunArtifactRepository:
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_loops(self, loops_df: pd.DataFrame) -> PipelineArtifacts:
        artifacts = PipelineArtifacts()
        loops_csv_path = self.output_dir / "loops.csv"
        loops_df.to_csv(loops_csv_path, index=False)
        artifacts.loops_csv = str(loops_csv_path)

        if len(loops_df) > 0 and all(
            col in loops_df.columns for col in ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
        ):
            bedpe_path = self.output_dir / "loops.bedpe"
            loops_df[["chrom1", "start1", "end1", "chrom2", "start2", "end2"]].to_csv(
                bedpe_path,
                sep="\t",
                header=False,
                index=False,
            )
            artifacts.loops_bedpe = str(bedpe_path)

        return artifacts

    def save_metrics(self, metrics: Dict[str, Any]) -> str:
        metrics_path = self.output_dir / "metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False, default=float)
        return str(metrics_path)

    def with_metrics(self, artifacts: PipelineArtifacts, metrics: Dict[str, Any]) -> PipelineArtifacts:
        artifacts.metrics_json = self.save_metrics(metrics)
        return artifacts

    def with_visuals(
        self,
        artifacts: PipelineArtifacts,
        *,
        sci_full_comparison: Optional[str] = None,
        apa_analysis: Optional[str] = None,
        executive_summary: Optional[str] = None,
        sci_track_fusion: Optional[str] = None,
        gt_loop_comparison: Optional[str] = None,
        top_loop_local_evidence: Optional[str] = None,
    ) -> PipelineArtifacts:
        artifacts.sci_full_comparison = sci_full_comparison
        artifacts.apa_analysis = apa_analysis
        artifacts.executive_summary = executive_summary
        artifacts.sci_track_fusion = sci_track_fusion
        artifacts.gt_loop_comparison = gt_loop_comparison
        artifacts.top_loop_local_evidence = top_loop_local_evidence
        return artifacts
