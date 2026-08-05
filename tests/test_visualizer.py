"""Tests for Visualizer module"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loopse.visualizer import Visualizer


@pytest.fixture
def sample_matrix():
    """Create a sample matrix for visualization"""
    np.random.seed(42)
    m = np.random.random((50, 50)) * 100
    m = (m + m.T) / 2  # Make symmetric
    return m


@pytest.fixture
def sample_loops():
    """Create sample loops DataFrame"""
    return pd.DataFrame({
        "chrom1": ["chr21", "chr21"],
        "start1": [200000, 300000],
        "end1": [210000, 310000],
        "chrom2": ["chr21", "chr21"],
        "start2": [400000, 600000],
        "end2": [410000, 610000],
        "score": [10.5, 8.3],
    })


@pytest.fixture
def visualizer():
    """Create a Visualizer instance"""
    with tempfile.TemporaryDirectory() as tmp:
        yield Visualizer(tmp)


def test_visualizer_init():
    """Test Visualizer initialization"""
    with tempfile.TemporaryDirectory() as tmp:
        viz = Visualizer(tmp)
        assert viz.output_dir == Path(tmp)
        assert viz.output_dir.exists()


def test_plot_full_comparison(visualizer, sample_matrix):
    """Test full comparison plot generation"""
    matrices = {
        "Original": sample_matrix,
        "Tensor": sample_matrix * 0.9,
        "Manifold": sample_matrix * 1.1,
        "Fusion": sample_matrix,
        "Detection": sample_matrix,
        "Multi-Omics": sample_matrix,
    }

    path = visualizer.plot_full_comparison(
        matrices,
        chrom="chr21",
        resolution=10000,
    )

    assert Path(path).exists()
    assert path.endswith("sci_full_comparison.png")


def test_plot_apa_analysis(visualizer):
    """Test APA analysis plot generation"""
    apa_matrix = np.random.random((21, 21)) * 10
    apa_matrix[10, 10] = 50  # Peak at center

    path = visualizer.plot_apa_analysis(
        apa_matrix,
        p2ll=3.5,
        z_score=8.2,
        chrom="chr21",
    )

    assert Path(path).exists()
    assert path.endswith("apa_analysis_final.png")


def test_plot_executive_summary(visualizer, sample_matrix):
    """Test executive summary plot generation"""
    results = {
        "raw_matrix": sample_matrix,
        "fusion_matrix": sample_matrix * 0.9,
        "detection_matrix": sample_matrix,
        "loops_detected": 10,
        "tads_detected": 5,
        "resolution": 10000,
    }
    path = visualizer.plot_executive_summary(results=results)

    assert Path(path).exists()
    assert path.endswith("executive_summary.png")


def test_plot_sci_track_fusion(visualizer, sample_matrix, sample_loops):
    """Test Sci-Track fusion plot generation"""
    # Convert DataFrame to list format for visualizer
    loops_list = []
    for _, row in sample_loops.iterrows():
        loops_list.append([
            row["start1"], row["end1"],
            row["start2"], row["end2"],
            row["score"]
        ])

    path = visualizer.plot_sci_track_fusion(
        fusion_matrix=sample_matrix,
        loops=loops_list,
        chrom="chr21",
        resolution=10000,
    )

    assert Path(path).exists()
    assert path.endswith("sci_track_fusion.png")


def test_plot_gt_loop_comparison(visualizer, sample_matrix, sample_loops):
    """Test ground truth comparison plot"""
    # Convert DataFrame to list format for visualizer
    pred_loops = []
    for _, row in sample_loops.iterrows():
        pred_loops.append([
            row["start1"], row["end1"],
            row["start2"], row["end2"],
            row["score"]
        ])

    gt_loops = [[200000, 210000, 400000, 410000, 5.0]]

    path = visualizer.plot_gt_loop_comparison(
        matrix=sample_matrix,
        pred_loops=pred_loops,
        gt_loops=gt_loops,
        chrom="chr21",
        resolution=10000,
    )

    assert Path(path).exists()


def test_plot_heatmap_with_sparse_data(visualizer):
    """Test heatmap plotting with sparse data"""
    # Create sparse matrix
    m = np.zeros((100, 100))
    m[20:25, 40:45] = 100  # Small enriched region

    # Should handle without errors
    path = visualizer.plot_full_comparison(
        {"Sparse": m},
        chrom="chr21",
        resolution=10000,
    )

    assert Path(path).exists()


def test_plot_with_large_matrix(visualizer):
    """Test plotting with large matrix (downsampling)"""
    m = np.random.random((2000, 2000)) * 100
    m = (m + m.T) / 2

    # Should handle large matrices by downsampling
    path = visualizer.plot_full_comparison(
        {"Large": m},
        chrom="chr21",
        resolution=10000,
    )

    assert Path(path).exists()


def test_visualizer_with_bin_offset(visualizer, sample_matrix, sample_loops):
    """Test visualizer with bin_offset parameter"""
    # Convert DataFrame to list format
    loops_list = []
    for _, row in sample_loops.iterrows():
        loops_list.append([
            row["start1"], row["end1"],
            row["start2"], row["end2"],
            row["score"]
        ])

    path = visualizer.plot_sci_track_fusion(
        fusion_matrix=sample_matrix,
        loops=loops_list,
        chrom="chr21",
        resolution=10000,
        bin_offset=33500000,  # 33.5Mb offset
    )

    assert Path(path).exists()
