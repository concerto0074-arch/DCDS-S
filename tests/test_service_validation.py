"""Tests for ValidationService module"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loopse.service.validation_service import ValidationService


@pytest.fixture
def sample_matrix():
    """Create a sample Hi-C matrix with loop-like patterns"""
    n = 100
    m = np.random.random((n, n)) * 10
    m = (m + m.T) / 2  # Make symmetric
    # Add some fake loops (high values at specific positions)
    for i, j in [(20, 40), (30, 60), (50, 80)]:
        m[i, j] = 100
        m[j, i] = 100
    return m


@pytest.fixture
def sample_loops_df():
    """Create sample loops dataframe"""
    return pd.DataFrame({
        "chrom1": ["chr21", "chr21", "chr21"],
        "start1": [200000, 300000, 500000],
        "end1": [210000, 310000, 510000],
        "chrom2": ["chr21", "chr21", "chr21"],
        "start2": [400000, 600000, 800000],
        "end2": [410000, 610000, 810000],
    })


def test_validation_service_init():
    """Test service initialization"""
    service = ValidationService()
    assert service.config == {}


def test_validation_service_init_with_config():
    """Test service initialization with config"""
    config = {"apa_window": 15}
    service = ValidationService(config)
    assert service.config == config


def test_run_apa_with_empty_loops():
    """Test APA with empty loops returns zeros"""
    service = ValidationService()
    m = np.random.random((50, 50))
    empty_df = pd.DataFrame()
    result = service.run_apa(empty_df, m, resolution=10000)
    assert result["p2ll"] == 0.0
    assert result["z_score"] == 0.0


def test_run_apa_with_loops(sample_loops_df, sample_matrix):
    """Test APA computation returns valid metrics"""
    service = ValidationService()
    result = service.run_apa(sample_loops_df, sample_matrix, resolution=10000)
    assert "apa_matrix" in result
    assert "p2ll" in result
    assert "z_score" in result
    assert isinstance(result["p2ll"], float)
    assert isinstance(result["z_score"], float)


def test_run_apa_matrix_shape():
    """Test APA matrix has expected shape with different window sizes"""
    service = ValidationService()
    m = np.random.random((100, 100)) * 10
    loops = pd.DataFrame({
        "chrom1": ["chr21"],
        "start1": [200000],
        "end1": [210000],
        "chrom2": ["chr21"],
        "start2": [400000],
        "end2": [410000],
    })
    # Test with window=10 (default)
    result = service.run_apa(loops, m, resolution=10000, window=10)
    # APA matrix should be 2*window+1 = 21x21
    assert result["apa_matrix"].shape == (21, 21)
    
    # Test with window=5
    result2 = service.run_apa(loops, m, resolution=10000, window=5)
    assert result2["apa_matrix"].shape == (11, 11)


def test_evaluate_against_gold_standard_missing_file():
    """Test evaluation with missing gold standard file returns empty result"""
    service = ValidationService()
    loops = pd.DataFrame({
        "chrom1": ["chr21"],
        "start1": [100000],
        "end1": [110000],
        "chrom2": ["chr21"],
        "start2": [200000],
        "end2": [210000],
    })
    # Should handle missing file gracefully (logs warning, returns empty result)
    result = service.evaluate_against_gold_standard(loops, "/nonexistent/gt.bedpe", "chr21")
    # Returns empty/default evaluation metrics
    assert "precision" in result
    assert "recall" in result
    assert result.get("tp", 0) == 0  # No true positives with missing GT


def test_run_apa_with_list_input():
    """Test APA with list of tuples input"""
    service = ValidationService()
    m = np.random.random((100, 100)) * 10
    loops = [(20, 40), (30, 60)]  # List of (bin_i, bin_j)
    result = service.run_apa(loops, m, resolution=10000)
    assert "p2ll" in result
    assert "z_score" in result
