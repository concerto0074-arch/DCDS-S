"""Tests for DataProcessor module"""
import numpy as np
import pytest

from loopse.data_processor import DataProcessor


def test_data_processor_init():
    """Test DataProcessor initialization"""
    dp = DataProcessor()
    assert dp.normalize is False
    assert dp.downsample_rate == 0.0

    dp2 = DataProcessor(normalize=False, downsample_rate=0.5)
    assert dp2.normalize is False
    assert dp2.downsample_rate == 0.5


def test_process_symmetric():
    """Test that processing makes matrix symmetric"""
    dp = DataProcessor(normalize=False)
    # Create asymmetric matrix
    m = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = dp.process(m)
    assert np.allclose(result, result.T)


def test_process_nan_handling():
    """Test NaN values are converted to 0"""
    dp = DataProcessor(normalize=False)
    m = np.array([[1.0, np.nan], [np.nan, 4.0]])
    result = dp.process(m)
    assert not np.any(np.isnan(result))
    assert result[0, 1] == 0.0
    assert result[1, 0] == 0.0


def test_process_inf_handling():
    """Test Inf values are converted to 0"""
    dp = DataProcessor(normalize=False)
    m = np.array([[1.0, np.inf], [-np.inf, 4.0]])
    result = dp.process(m)
    assert not np.any(np.isinf(result))
    assert result[0, 1] == 0.0
    assert result[1, 0] == 0.0


def test_process_non_negative():
    """Test all values are non-negative"""
    dp = DataProcessor(normalize=False)
    m = np.array([[1.0, -5.0], [-3.0, 4.0]])
    result = dp.process(m)
    assert np.all(result >= 0)


def test_process_downsample():
    """Test downsample reduces values"""
    dp = DataProcessor(normalize=False, downsample_rate=0.5)
    m = np.ones((100, 100)) * 10.0
    result = dp.process(m)
    # After downsampling, many values should be 0
    zero_count = np.sum(result == 0)
    # Should have roughly 50% zeros (allow for randomness)
    assert zero_count > 1000


def test_compute_distance_decay():
    """Test distance decay computation"""
    # Create matrix with decreasing diagonal values
    n = 10
    m = np.zeros((n, n))
    for d in range(n):
        for i in range(n - d):
            m[i, i + d] = 10.0 / (d + 1)
            m[i + d, i] = 10.0 / (d + 1)

    decay = DataProcessor.compute_distance_decay(m)
    assert len(decay) == n
    # Decay should generally decrease or stay similar
    assert decay[0] >= decay[-1] or np.isclose(decay[0], decay[-1])


def test_normalize_by_distance():
    """Test distance normalization"""
    n = 10
    m = np.random.random((n, n)) * 10
    m = (m + m.T) / 2  # Make symmetric

    result = DataProcessor.normalize_by_distance(m)
    assert result.shape == m.shape
    assert not np.any(np.isnan(result))
    assert not np.any(np.isinf(result))


def test_ice_normalize():
    """Test ICE normalization"""
    m = np.random.random((50, 50)) * 100
    m = (m + m.T) / 2  # Make symmetric

    result = DataProcessor._ice_normalize(m, max_iter=10)
    assert result.shape == m.shape
    assert not np.any(np.isnan(result))


def test_process_full_pipeline():
    """Test full processing pipeline"""
    dp = DataProcessor(normalize=True, downsample_rate=0.0)
    m = np.random.random((50, 50)) * 100
    # Add some NaN values
    m[10, 20] = np.nan
    m[20, 10] = np.nan

    result = dp.process(m)

    # Check all post-conditions
    assert result.shape == m.shape
    assert not np.any(np.isnan(result))
    assert not np.any(np.isinf(result))
    assert np.all(result >= 0)
    assert np.allclose(result, result.T)  # Symmetric
