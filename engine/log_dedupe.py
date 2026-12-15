#!/usr/bin/env python3
"""把多 rank Worker 的重复日志去重成一份。

用法：log_dedupe.py -- <command> [args...]

vLLM 每个 TP rank 起一个 Worker_* 进程，各自会打印相同的 INFO/WARNING 行，
带 ``(Worker_TPx_EPx pid=N)`` 前缀。本脚本作为 supervisor 以合并后的
stdout/stderr 运行引擎、转发信号并传递退出码；Worker 行去掉前缀与时间戳后
若同一条消息在 WINDOW_S 内已出现过，则只保留首次那一份。

ERROR/CRITICAL 级别和 Traceback/异常文本永远原样输出（报错时各 rank 的消息
都看得到）。
"""

import os
import re
import signal
import subprocess
import sys
import time

WINDOW_S = 20.0
RAW_MAX_BYTES = 100 * 1024 * 1024
PREFIX_RE = re.compile(
    r"^\((Worker(?:_[A-Za-z0-9_]+)?|VllmWorker-\d+) pid=\d+\) (.*)$"
)
TS_RE = re.compile(r"\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:[.,]\d+)?")
ERROR_RE = re.compile(
    r"Traceback \(most recent call last\)|"
    r"\b(?:ERROR|CRITICAL|FATAL)\b|"
    r"\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)\b"
)


class RawLog:
    """全量原始行（去重前）落盘到宿主可见目录；超限轮转一份 .1。"""

    def __init__(self) -> None:
        self.path = ""
        self._fh = None
        raw_dir = os.environ.get("LOG_DEDUPE_RAW_DIR")
        if raw_dir is None:
            raw_dir = "/root/.cache/vllm-logs"
        if not raw_dir:
            return
        tag = os.environ.get("LOG_DEDUPE_TAG", "engine")
        try:
            os.makedirs(raw_dir, exist_ok=True)
            self.path = os.path.join(raw_dir, f"raw-{tag}-{os.getpid()}.log")
            self._fh = open(self.path, "a", encoding="utf-8", errors="replace")
        except OSError:
            self.path = ""
            self._fh = None

    def write(self, line: str) -> None:
        if self._fh is None:
            return
        try:
            self._fh.write(line + "\n")
            self._fh.flush()
            if self._fh.tell() > RAW_MAX_BYTES:
                self._fh.close()
                os.replace(self.path, self.path + ".1")
                self._fh = open(self.path, "a", encoding="utf-8", errors="replace")
        except OSError:
            pass

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None


def main(argv: list[str]) -> int:
    args = argv[1:]
    if args and args[0] == "--":
        args = args[1:]
    if not args:
        print("usage: log_dedupe.py -- <command> [args...]", file=sys.stderr)
        return 2

    child = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )

    def forward(signum, _frame):
        try:
            child.send_signal(signum)
        except ProcessLookupError:
            pass

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, forward)
        except ValueError:
            pass

    out = sys.stdout
    raw_log = RawLog()
    seen: dict[str, float] = {}
    suppressed = 0
    try:
        for raw in child.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\n")
            raw_log.write(line)
            match = PREFIX_RE.match(line)
            if match and not ERROR_RE.search(line):
                key = TS_RE.sub("", match.group(2)).strip()
                now = time.monotonic()
                last = seen.get(key)
                if last is not None and now - last < WINDOW_S:
                    seen[key] = now
                    suppressed += 1
                    continue
                seen[key] = now
                if len(seen) > 4096:
                    seen = {k: v for k, v in seen.items() if now - v < WINDOW_S}
            out.write(line + "\n")
            out.flush()
    finally:
        rc = child.wait()
        raw_log.close()
    if rc < 0:
        rc = 128 - rc  # 被信号终止时沿用 shell 的 128+N 约定
    if suppressed:
        out.write(f"[log-dedupe] suppressed {suppressed} duplicate worker log line(s)\n")
        out.flush()
    return rc
    if rc < 0:
        rc = 128 - rc  # 被信号终止时沿用 shell 的 128+N 约定
    if suppressed:
        out.write(f"[log-dedupe] suppressed {suppressed} duplicate worker log line(s)\n")
        out.flush()
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
