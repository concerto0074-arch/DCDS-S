"""Tests for HiCRepository module"""
import tempfile
from pathlib import Path

import numpy as np
import pytest

from loopse.repository.hic_repository import HiCRepository


def test_hic_repository_init():
    """Test repository initialization"""
    repo = HiCRepository("/path/to/file.cool")
    assert repo.cool_path == "/path/to/file.cool"
    assert repo._cooler is None


def test_hic_repository_init_no_path():
    """Test repository can be initialized without path"""
    repo = HiCRepository()
    assert repo.cool_path is None


def test_load_raises_without_cooler(monkeypatch):
    """Test load raises error when cooler not available"""
    monkeypatch.setattr("loopse.repository.hic_repository.HAS_COOLER", False)
    repo = HiCRepository("/fake.cool")
    with pytest.raises(ImportError):
        repo.load()


def test_get_matrix_raises_when_not_loaded():
    """Test get_matrix raises when cooler not loaded"""
    repo = HiCRepository("/fake.cool")
    with pytest.raises(RuntimeError, match="Cool file not loaded"):
        repo.get_matrix("chr21")


def test_preprocess_static_method():
    """Test matrix preprocessing"""
    # Create asymmetric matrix with NaN and negative values
    m = np.array([
        [1.0, 2.0, np.nan],
        [4.0, 5.0, 6.0],
        [0.0, 8.0, -1.0]
    ])
    result = HiCRepository._preprocess(m)
    
    # Should be symmetric
    assert np.allclose(result, result.T)
    # NaN should be 0
    assert not np.any(np.isnan(result))
    # Negative values should be 0
    assert np.all(result >= 0)


def test_preprocess_symmetric_input():
    """Test preprocessing preserves symmetry for already symmetric matrix"""
    m = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 5.0],
        [3.0, 5.0, 6.0]
    ])
    result = HiCRepository._preprocess(m)
    assert np.allclose(result, m)


def test_preprocess_inf_values():
    """Test preprocessing handles inf values"""
    m = np.array([
        [1.0, np.inf],
        [2.0, 3.0]
    ])
    result = HiCRepository._preprocess(m)
    assert not np.any(np.isinf(result))
    assert not np.any(np.isnan(result))


def test_get_chromosomes_empty_when_not_loaded():
    """Test get_chromosomes returns empty list when not loaded"""
    repo = HiCRepository()
    assert repo.get_chromosomes() == []


def test_load_raises_without_path():
    """Test load raises when no path specified"""
    repo = HiCRepository()
    with pytest.raises(ValueError, match="No cool path specified"):
        repo.load()
