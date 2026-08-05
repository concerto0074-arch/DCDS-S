"""Tests for logger_setup module"""
import logging

from loopse.utils.logger_setup import setup_logger


def test_setup_logger_returns_logger():
    """Test setup_logger returns a Logger instance"""
    logger = setup_logger("test_logger_1")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "test_logger_1"


def test_setup_logger_sets_level():
    """Test logger level is set correctly"""
    logger = setup_logger("test_logger_2", level=logging.DEBUG)
    assert logger.level == logging.DEBUG


def test_setup_logger_has_handler():
    """Test logger has at least one handler"""
    logger = setup_logger("test_logger_3")
    assert len(logger.handlers) > 0
    assert isinstance(logger.handlers[0], logging.StreamHandler)


def test_setup_logger_same_name_reuse():
    """Test calling setup_logger twice with same name doesn't add duplicate handlers"""
    logger1 = setup_logger("test_logger_4")
    handler_count = len(logger1.handlers)
    logger2 = setup_logger("test_logger_4")  # Same name
    assert len(logger2.handlers) == handler_count  # Should not add more handlers


def test_logger_output(capsys):
    """Test logger actually outputs messages"""
    logger = setup_logger("test_logger_5", level=logging.INFO)
    logger.info("Test message")
    captured = capsys.readouterr()
    assert "Test message" in captured.err or "Test message" in captured.out
