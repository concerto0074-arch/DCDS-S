"""
Logger Setup — 日志系统配置

使用 loguru 或标准 logging 提供统一日志接口
"""

import logging
import sys


def setup_logger(name: str = "loopse", level: int = logging.INFO) -> logging.Logger:
    """
    设置 LoopSE 日志器

    Parameters
    ----------
    name : str
        日志器名称
    level : int
        日志级别

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)

    return logger
