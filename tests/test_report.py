"""Tests for ReportGenerator — HTML report template export"""
import tempfile
from pathlib import Path

from loopse.schema.pipeline_schema import PipelineArtifacts, PipelineExecutionResult
from loopse.service.report_generator import ReportGenerator, _flatten_dict


def _make_result(**overrides) -> PipelineExecutionResult:
    defaults = dict(
        output_dir="/tmp/out",
        elapsed=12.5,
        loops_detected=42,
        metrics={
            "summary": {
                "tads_detected": 15,
                "tensor_fit_score": 87.3,
                "loops_detected": 42,
                "apa_p2ll": 5.37,
                "apa_z_score": 12.95,
                "tensor_sr_resolution": 5000,
                "tensor_sr_r2": 0.97,
                "tensor_sr_snr_db": 10.5,
            },
        },
        artifacts=PipelineArtifacts(),
    )
    defaults.update(overrides)
    return PipelineExecutionResult(**defaults)


def test_generate_basic_report():
    with tempfile.TemporaryDirectory() as tmp:
        gen = ReportGenerator(tmp)
        result = _make_result()
        path = gen.generate(result, chrom="chr21", resolution=10000)
        assert Path(path).exists()
        html = Path(path).read_text(encoding="utf-8")
        assert "chr21" in html
        assert "10000bp" in html
        assert "42" in html  # loops detected
        assert "LoopSE" in html


def test_generate_with_evaluation():
    with tempfile.TemporaryDirectory() as tmp:
        gen = ReportGenerator(tmp)
        result = _make_result(metrics={
            "summary": {"tads_detected": 10, "loops_detected": 20},
            "evaluation": {
                "precision": 0.087,
                "recall": 0.069,
                "f1": 0.077,
                "in_range_f1": 0.157,
                "tp": 11, "fp": 115, "fn": 90,
                "in_range_gt": 9,
            },
        })
        path = gen.generate(result, chrom="chr21", resolution=10000)
        html = Path(path).read_text(encoding="utf-8")
        assert "Evaluation vs Gold Standard" in html
        assert "0.077" in html
        assert "badge" in html


def test_generate_with_config():
    with tempfile.TemporaryDirectory() as tmp:
        gen = ReportGenerator(tmp)
        result = _make_result()
        config = {"tensor": {"rank": 8, "target_res": 2000}, "detector": {"fdr_threshold": 0.05}}
        path = gen.generate(result, chrom="chr21", resolution=10000, config=config)
        html = Path(path).read_text(encoding="utf-8")
        assert "tensor.rank" in html
        assert "8" in html


def test_generate_with_embedded_images():
    with tempfile.TemporaryDirectory() as tmp:
        gen = ReportGenerator(tmp)
        # Create a dummy PNG
        img_path = Path(tmp) / "test_img.png"
        import struct
        # Minimal valid PNG: 8-byte header + IHDR + IEND
        png_header = b'\x89PNG\r\n\x1a\n'
        ihdr_data = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
        ihdr_crc = b'\x00\x00\x00\x00'
        ihdr = struct.pack('>I', 13) + b'IHDR' + ihdr_data + ihdr_crc
        iend = struct.pack('>I', 0) + b'IEND' + b'\x00\x00\x00\x00'
        img_path.write_bytes(png_header + ihdr + iend)

        artifacts = PipelineArtifacts(sci_full_comparison=str(img_path))
        result = _make_result(artifacts=artifacts)
        path = gen.generate(result, chrom="chr21", resolution=10000)
        html = Path(path).read_text(encoding="utf-8")
        assert "data:image/png;base64," in html


def test_flatten_dict():
    flat = _flatten_dict({"a": {"b": 1, "c": {"d": 2}}, "e": 3})
    assert flat["a.b"] == "1"
    assert flat["a.c.d"] == "2"
    assert flat["e"] == "3"


def test_report_api_not_found():
    from fastapi.testclient import TestClient
    from loopse.api import app
    client = TestClient(app)
    resp = client.get("/api/v1/runs/nonexistent/report")
    assert resp.status_code == 404
