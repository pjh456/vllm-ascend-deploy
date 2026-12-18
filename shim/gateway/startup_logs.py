"""把 P/D 启动日志带前缀转发到 stdout（docker logs 可见）。"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Callable

logger = logging.getLogger("gateway.startup_logs")


class StartupLogTailer:
    """轮询若干文件的新增内容并逐行打日志；两者 ready 后自动结束。"""

    def __init__(
        self,
        paths: tuple[tuple[str, str], ...],
        *,
        sleep: Callable[[float], object] | None = None,
        interval_s: float = 1.0,
    ) -> None:
        self.paths = paths
        self._sleep = sleep or asyncio.sleep
        self.interval_s = interval_s

    async def tail(self, is_ready: Callable[[], bool]) -> None:
        pos = {path: 0 for _tag, path in self.paths}
        buf = {path: b"" for _tag, path in self.paths}
        while not is_ready():
            for tag, path in self.paths:
                try:
                    size = os.path.getsize(path)
                except OSError:
                    continue
                if size < pos[path]:  # 文件被截断/轮转
                    pos[path] = 0
                    buf[path] = b""
                if size == pos[path]:
                    continue
                try:
                    with open(path, "rb") as f:
                        f.seek(pos[path])
                        data = f.read(size - pos[path])
                except OSError as exc:
                    logger.warning("startup log tail %s: %s", path, exc)
                    continue
                pos[path] = size
                chunk = buf[path] + data
                while b"\n" in chunk:
                    line, chunk = chunk.split(b"\n", 1)
                    buf[path] = chunk
                    text = line.decode("utf-8", errors="replace").rstrip("\r")
                    if text:
                        logger.info("[%s] %s", tag, text)
            await self._sleep(self.interval_s)
        logger.info("Both backends ready; stopping startup log tail")
