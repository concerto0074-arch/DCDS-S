from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from .config_schema import (
    DataConfig,
    DetectorConfig,
    ManifoldConfig as ManifoldConfigSchema,
    PipelineConfig,
    StructEntropyConfig as StructEntropyConfigSchema,
    TensorConfig as TensorConfigSchema,
)


class PipelineArtifacts(BaseModel):
    loops_csv: Optional[str] = None
    loops_bedpe: Optional[str] = None
    metrics_json: Optional[str] = None
    report_html: Optional[str] = None
    sci_full_comparison: Optional[str] = None
    apa_analysis: Optional[str] = None
    executive_summary: Optional[str] = None
    sci_track_fusion: Optional[str] = None
    gt_loop_comparison: Optional[str] = None
    top_loop_local_evidence: Optional[str] = None


class PipelineExecutionRequest(BaseModel):
    cool_path: str = ""
    chrom: str = "chr21"
    downsample: float = Field(default=0.0, ge=0.0, le=1.0)
    output_dir: Optional[str] = None
    gt_path: Optional[str] = None
    resolution_override: Optional[int] = Field(default=None, gt=0)
    fdr_override: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    struct_entropy: StructEntropyConfigSchema = Field(default_factory=StructEntropyConfigSchema)
    tensor: TensorConfigSchema = Field(default_factory=TensorConfigSchema)
    manifold: ManifoldConfigSchema = Field(default_factory=ManifoldConfigSchema)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        *,
        cool_path: Optional[str] = None,
        chrom: Optional[str] = None,
        downsample: Optional[float] = None,
        output_dir: Optional[str] = None,
        gt_path: Optional[str] = None,
        resolution_override: Optional[int] = None,
        fdr_override: Optional[float] = None,
    ) -> "PipelineExecutionRequest":
        pipeline_section = config.get("pipeline", {}) or {}
        data_section = config.get("data", {}) or {}
        struct_entropy_section = config.get("struct_entropy", {}) or {}
        tensor_section = config.get("tensor", {}) or {}
        manifold_section = config.get("manifold", {}) or {}
        detector_section = config.get("detector", {}) or {}

        data_config = DataConfig(**data_section)

        return cls(
            cool_path=cool_path or data_config.cool_path,
            chrom=chrom or data_config.chrom,
            downsample=data_config.downsample_rate if downsample is None else downsample,
            output_dir=output_dir,
            gt_path=data_section.get("gt_path") if gt_path is None else gt_path,
            resolution_override=resolution_override,
            fdr_override=fdr_override,
            pipeline=PipelineConfig(**pipeline_section),
            data=data_config,
            struct_entropy=StructEntropyConfigSchema(**struct_entropy_section),
            tensor=TensorConfigSchema(**tensor_section),
            manifold=ManifoldConfigSchema(**manifold_section),
            detector=DetectorConfig(**detector_section),
        )


class PipelineExecutionResult(BaseModel):
    output_dir: str
    elapsed: float
    loops_detected: int
    metrics: Dict[str, Any] = Field(default_factory=dict)
    artifacts: PipelineArtifacts = Field(default_factory=PipelineArtifacts)
