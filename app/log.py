"""日志：同时输出到控制台和 data/logs/visiongrasp-日期.log（每天一个文件，保留 30 天）。

不用 TimedRotatingFileHandler：它在零点要给文件改名，Windows 上同时开着两个程序（或文件被占用）时会改名失败、
不停报错。这里直接按日期取文件名，过了零点自动换新文件，不需要改名。
"""
from __future__ import annotations

import logging
import time
from datetime import date

from app.config import DATA_DIR

KEEP_DAYS = 30


class DailyFileHandler(logging.FileHandler):
    """按日期写文件：visiongrasp-2026-12-03.log。"""

    def __init__(self, folder):
        self.folder = folder
        self.day = date.today()
        super().__init__(self._path(), encoding="utf-8", delay=True)

    def _path(self) -> str:
        return str(self.folder / f"visiongrasp-{self.day.isoformat()}.log")

    def emit(self, record: logging.LogRecord) -> None:
        if date.today() != self.day:            # 过了零点：换到新的一天的文件
            self.day = date.today()
            self.close()
            self.baseFilename = self._path()
        super().emit(record)


def _clean_old(folder) -> None:
    cutoff = time.time() - KEEP_DAYS * 86400
    for f in folder.glob("visiongrasp*.log*"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass                                 # 被占用的旧文件下次再删


def setup(level: int = logging.INFO) -> None:
    log_dir = DATA_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    _clean_old(log_dir)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    file_handler = DailyFileHandler(log_dir)
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers[:] = [file_handler, console]
