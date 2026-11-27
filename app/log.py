"""日志：同时输出到控制台和 data/logs/ 下按天滚动的文件（保留 30 天）。"""
from __future__ import annotations

import logging
from logging.handlers import TimedRotatingFileHandler

from app.config import DATA_DIR


def setup(level: int = logging.INFO) -> None:
    log_dir = DATA_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    file_handler = TimedRotatingFileHandler(log_dir / "visiongrasp.log", when="midnight",
                                            backupCount=30, encoding="utf-8")
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers[:] = [file_handler, console]
