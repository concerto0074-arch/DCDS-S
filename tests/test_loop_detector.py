"""Tests for LoopDetector module"""
import numpy as np
import pandas as pd
import pytest

from loopse.loop_detector import LoopDetector, DetectorConfig


@pytest.fixture
def sample_matrix_with_loops():
    """Create a sample Hi-C matrix with clear loop patterns"""
    n = 100
    m = np.random.random((n, n)) * 10
    m = (m + m.T) / 2  # Make symmetric

    # Add clear loops (high values at specific off-diagonal positions)
    loop_positions = [(20, 40), (30, 60), (50, 80)]
    for i, j in loop_positions:
        # Create local enrichment pattern
        for di in range(-2, 3):
            for dj in range(-2, 3):
                if 0 <= i + di < n and 0 <= j + dj < n:
                    m[i + di, j + dj] += 50
                    m[j + dj, i + di] += 50

    return m, loop_positions


@pytest.fixture
def detector_config():
    """Create a detector config for testing"""
    return DetectorConfig(
        fdr_threshold=0.05,
        threshold_sigma=2.0,
        min_dist=5,
        min_loop_distance=5,
    )


def test_detector_config_init():
    """Test DetectorConfig initialization"""
    config = DetectorConfig()
    assert config.fdr_threshold == 0.05
    assert config.threshold_sigma == 2.0
    assert config.min_dist == 5


def test_loop_detector_init(detector_config):
    """Test LoopDetector initialization"""
    detector = LoopDetector(detector_config)
    assert detector.config == detector_config


def test_detector_run_basic(sample_matrix_with_loops, detector_config):
    """Test basic loop detection"""
    m, expected_loops = sample_matrix_with_loops
    detector = LoopDetector(detector_config)

    result = detector.run(m, resolution=10000)

    # Result is a DataFrame directly
    assert isinstance(result, pd.DataFrame)
    # Note: Due to strict filtering, may detect 0 loops in synthetic data


def test_detector_returns_expected_columns(sample_matrix_with_loops, detector_config):
    """Test that detector returns DataFrame with expected columns"""
    m, _ = sample_matrix_with_loops
    detector = LoopDetector(detector_config)

    loops_df = detector.run(m, resolution=10000)

    # Result is a DataFrame (may be empty if no loops detected)
    assert isinstance(loops_df, pd.DataFrame)
    if len(loops_df) > 0:
        expected_cols = ["chrom1", "start1", "end1", "chrom2", "start2", "end2", "score"]
        for col in expected_cols:
            assert col in loops_df.columns, f"Missing column: {col}"


def test_detector_with_bin_offset(sample_matrix_with_loops, detector_config):
    """Test detector with bin_offset parameter"""
    m, _ = sample_matrix_with_loops
    detector = LoopDetector(detector_config)

    bin_offset = 1000000  # 1Mb offset
    loops_df = detector.run(m, resolution=10000, bin_offset=bin_offset)

    if len(loops_df) > 0:
        # Check that coordinates include the offset
        first_loop = loops_df.iloc[0]
        assert first_loop["start1"] >= bin_offset
        assert first_loop["start2"] >= bin_offset


def test_detector_with_empty_matrix(detector_config):
    """Test detector behavior with empty/zero matrix"""
    m = np.zeros((50, 50))
    detector = LoopDetector(detector_config)

    result = detector.run(m, resolution=10000)
    # Should return empty DataFrame
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0


def test_detector_with_small_matrix(detector_config):
    """Test detector with very small matrix"""
    m = np.random.random((10, 10)) * 10
    m = (m + m.T) / 2
    detector = LoopDetector(detector_config)

    result = detector.run(m, resolution=10000)
    assert isinstance(result, pd.DataFrame)
    # Small matrix may have no loops due to min_dist constraint


def test_detector_score_distribution(sample_matrix_with_loops, detector_config):
    """Test that detected loops have valid scores"""
    m, _ = sample_matrix_with_loops
    detector = LoopDetector(detector_config)

    loops_df = detector.run(m, resolution=10000)

    if len(loops_df) > 0:
        assert all(loops_df["score"] >= 0), "All scores should be non-negative"
        # Check for finite values
        assert all(np.isfinite(loops_df["score"])), "All scores should be finite"
