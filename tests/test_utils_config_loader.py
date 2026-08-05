"""Tests for config_loader module"""
import tempfile
from pathlib import Path

import pytest

from loopse.utils.config_loader import load_config, _default_config


def test_load_default_config():
    """Test loading default config when file not specified"""
    config = load_config()
    assert "pipeline" in config
    assert "data" in config
    assert "struct_entropy" in config
    assert "tensor" in config
    assert "manifold" in config
    assert "detector" in config


def test_load_default_config_file_not_exists():
    """Test fallback to defaults when config file doesn't exist"""
    config = load_config("/nonexistent/path/config.yaml")
    assert config == _default_config()


def test_load_custom_config():
    """Test loading custom YAML config"""
    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp) / "test_config.yaml"
        config_path.write_text("""
pipeline:
  use_tensor: false
  use_manifold: false
data:
  cool_path: "/custom/path.cool"
  chrom: "chr1"
  resolution: 5000
detector:
  fdr_threshold: 0.01
""")
        config = load_config(str(config_path))
        assert config["pipeline"]["use_tensor"] is False
        assert config["data"]["cool_path"] == "/custom/path.cool"
        assert config["data"]["chrom"] == "chr1"
        assert config["data"]["resolution"] == 5000
        assert config["detector"]["fdr_threshold"] == 0.01


def test_default_config_has_all_sections():
    """Verify default config has all expected sections"""
    config = _default_config()
    required_sections = [
        "pipeline", "data", "struct_entropy", "tensor",
        "manifold", "detector"
    ]
    for section in required_sections:
        assert section in config, f"Missing section: {section}"


def test_default_config_values():
    """Verify key default values are correct"""
    config = _default_config()
    # Check some key defaults
    assert config["pipeline"]["use_tensor"] is True
    assert config["detector"]["fdr_threshold"] == 0.05
    assert config["detector"]["threshold_sigma"] == 2.0
    assert config["struct_entropy"]["entropy_threshold"] == 0.0
