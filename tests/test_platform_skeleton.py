"""Tests for the platform skeleton: schema, repository, pipeline service wiring"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loopse.schema.pipeline_schema import (
    PipelineArtifacts,
    PipelineExecutionRequest,
    PipelineExecutionResult,
)
from loopse.schema.config_schema import DataConfig, DetectorConfig
from loopse.repository.run_artifact_repository import RunArtifactRepository


# ---------- Schema ----------

def test_pipeline_execution_request_defaults():
    req = PipelineExecutionRequest()
    assert req.cool_path == ""
    assert req.chrom == "chr21"
    assert req.pipeline.use_tensor is True
    assert req.tensor.rank == 0
    assert req.detector.fdr_threshold == 0.05


def test_pipeline_execution_request_from_config():
    config = {
        "pipeline": {"use_tensor": False},
        "data": {"cool_path": "/tmp/test.cool", "chrom": "chr1", "gt_path": "/tmp/gt.bedpe"},
        "struct_entropy": {"max_levels": 5},
        "tensor": {"rank": 8, "target_res": 2000},
        "manifold": {"n_neighbors": 15},
        "detector": {"fdr_threshold": 0.05},
    }
    req = PipelineExecutionRequest.from_config(
        config,
        cool_path="/override/cool.cool",
        gt_path="/override/gt.bedpe",
    )
    assert req.cool_path == "/override/cool.cool"
    assert req.gt_path == "/override/gt.bedpe"
    assert req.pipeline.use_tensor is False
    assert req.tensor.rank == 8
    assert req.tensor.target_res == 2000
    assert req.manifold.n_neighbors == 15
    assert req.detector.fdr_threshold == 0.05


def test_pipeline_artifacts_default_none():
    artifacts = PipelineArtifacts()
    assert artifacts.loops_csv is None
    assert artifacts.metrics_json is None


def test_pipeline_execution_result_fields():
    result = PipelineExecutionResult(
        output_dir="/tmp/out",
        elapsed=1.23,
        loops_detected=5,
        metrics={"summary": {}},
    )
    assert result.loops_detected == 5
    assert result.elapsed == 1.23
    assert result.artifacts.loops_csv is None


def test_data_config_gt_path():
    cfg = DataConfig(gt_path="/some/gt.bedpe")
    assert cfg.gt_path == "/some/gt.bedpe"


def test_detector_config_extended_fields():
    cfg = DetectorConfig(
        od_ratio_short_range=8.0,
        short_range_threshold=20,
        donut_w_size=11,
        donut_hollow=4,
    )
    assert cfg.od_ratio_short_range == 8.0
    assert cfg.short_range_threshold == 20
    assert cfg.donut_w_size == 11
    assert cfg.donut_hollow == 4


# ---------- RunArtifactRepository ----------

def test_artifact_repository_save_loops_csv():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunArtifactRepository(tmp)
        df = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
        artifacts = repo.save_loops(df)
        assert artifacts.loops_csv is not None
        assert Path(artifacts.loops_csv).exists()


def test_artifact_repository_save_loops_bedpe():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunArtifactRepository(tmp)
        df = pd.DataFrame({
            "chrom1": ["chr21"], "start1": [100], "end1": [200],
            "chrom2": ["chr21"], "start2": [300], "end2": [400],
        })
        artifacts = repo.save_loops(df)
        assert artifacts.loops_bedpe is not None
        assert Path(artifacts.loops_bedpe).exists()


def test_artifact_repository_save_metrics():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunArtifactRepository(tmp)
        path = repo.save_metrics({"f1": 0.5, "numpy_val": np.float64(0.77)})
        assert Path(path).exists()
        with open(path) as f:
            data = json.load(f)
        assert data["f1"] == 0.5


def test_artifact_repository_with_visuals():
    with tempfile.TemporaryDirectory() as tmp:
        repo = RunArtifactRepository(tmp)
        artifacts = PipelineArtifacts()
        artifacts = repo.with_visuals(
            artifacts,
            sci_full_comparison="/tmp/a.png",
            apa_analysis="/tmp/b.png",
        )
        assert artifacts.sci_full_comparison == "/tmp/a.png"
        assert artifacts.apa_analysis == "/tmp/b.png"


# ---------- Import wiring ----------

def test_top_level_imports():
    from loopse import PipelineService, RunArtifactRepository
    from loopse import PipelineExecutionRequest, PipelineExecutionResult
    assert PipelineService is not None
    assert RunArtifactRepository is not None
    assert PipelineExecutionRequest is not None
    assert PipelineExecutionResult is not None
