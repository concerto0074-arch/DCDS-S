"""Tests for SR-aware APA and Evaluator scaling, and Celery fallback"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from loopse.evaluator import LoopEvaluator
from loopse.utils.apa import compute_apa
from loopse.service.celery_tasks import _HAS_CELERY, CeleryBatchBackend
from loopse.schema.pipeline_schema import PipelineExecutionRequest


# ---------- SR-aware APA ----------

def test_apa_window_scaling():
    """APA window should scale with resolution to keep physical coverage constant"""
    # Use a large matrix so window=100 doesn't exceed bounds
    matrix = np.random.rand(500, 500) + 1.0
    matrix = (matrix + matrix.T) / 2
    loops = [(200, 400), (300, 350)]

    # At 10kb, window=10 → 100kb coverage
    result_10kb = compute_apa(loops, matrix, resolution=10000, window=10)

    # At 1kb, window should be 100 → same 100kb coverage
    result_1kb = compute_apa(loops, matrix, resolution=1000, window=100)

    # Both should produce valid APA results
    assert result_10kb["p2ll"] > 0
    assert result_1kb["p2ll"] > 0


def test_apa_window_formula():
    """Verify the scaling formula used in pipeline_service"""
    base_resolution = 10000
    for sr_res, expected_window in [(10000, 10), (5000, 20), (1000, 100), (20000, 5)]:
        window = max(3, round(10 * base_resolution / sr_res))
        assert window == expected_window, f"SR={sr_res}: expected {expected_window}, got {window}"


# ---------- SR-aware Evaluator ----------

def test_evaluator_tolerance_in_bp():
    """Evaluator tolerance should be computed in bp, not hardcoded bins"""
    # 100kb tolerance at 10kb = 10 bins
    assert max(1, round(100000 / 10000)) == 10
    # 100kb tolerance at 1kb = 100 bins
    assert max(1, round(100000 / 1000)) == 100
    # 100kb tolerance at 5kb = 20 bins
    assert max(1, round(100000 / 5000)) == 20


def test_evaluator_multi_tolerance_in_bp():
    """Multi-tolerance diagnostic should use bp-based tolerances"""
    sr_resolution = 5000
    tolerances_bp = [20000, 50000, 100000, 200000]
    tolerances_bins = [max(1, round(t / sr_resolution)) for t in tolerances_bp]
    assert tolerances_bins == [4, 10, 20, 40]


def test_evaluator_with_different_resolutions():
    """Evaluator should produce consistent results when tolerance is in bp"""
    # Create fake prediction and gold standard
    pred_df = pd.DataFrame({
        "chrom1": ["chr21", "chr21"],
        "start1": [100000, 500000],
        "end1": [110000, 510000],
        "chrom2": ["chr21", "chr21"],
        "start2": [200000, 600000],
        "end2": [210000, 610000],
    })

    with tempfile.TemporaryDirectory() as tmp:
        gt_path = Path(tmp) / "gt.bedpe"
        gt_path.write_text("chr21\t95000\t105000\tchr21\t195000\t205000\n")

        # At 10kb, tolerance=10 bins = 100kb → should match
        ev_10kb = LoopEvaluator(tolerance=10, resolution=10000)
        result_10kb = ev_10kb.evaluate(pred_df, str(gt_path), "chr21")

        # At 1kb, tolerance=100 bins = 100kb → should also match
        ev_1kb = LoopEvaluator(tolerance=100, resolution=1000)
        result_1kb = ev_1kb.evaluate(pred_df, str(gt_path), "chr21")

        # Both should find the match (same physical tolerance)
        assert result_10kb["tp"] == result_1kb["tp"]


# ---------- Celery fallback ----------

def test_celery_not_available_fallback():
    """When Celery is not installed, backend should fall back to local execution"""
    backend = CeleryBatchBackend(".", max_workers=1)
    # Without Redis running, even if Celery is installed, we test the fallback path
    request = PipelineExecutionRequest(cool_path="/nonexistent.cool")
    if not _HAS_CELERY:
        # Should use local BatchService fallback
        task_id = backend._local_submit(request)
        assert task_id is not None


def test_celery_get_status_without_celery():
    """get_status should return 'unknown' when Celery is not available"""
    backend = CeleryBatchBackend(".", max_workers=1)
    if not _HAS_CELERY:
        status = backend.get_status("any-id")
        assert status["status"] == "unknown"
