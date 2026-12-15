#!/usr/bin/env python3
"""把多 rank Worker 的重复日志去重成一份。

用法：log_dedupe.py -- <command> [args...]

vLLM 每个 TP rank 起一个 Worker_* 进程，各自会打印相同的 INFO/WARNING 行，
带 ``(Worker_TPx_EPx pid=N)`` 前缀。本脚本作为 supervisor 以合并后的
stdout/stderr 运行引擎、转发信号并传递退出码。

Worker 行去掉前缀与时间戳后按「rank 集合」去重：记录每个消息已出现过的
worker 身份（Worker_TPx_EPx / VllmWorker-N），每个 rank 只放行第一次，同一
rank 反复打印同一消息不会消耗其他 rank 的次数；见过全部 ``LOG_DEDUPE_RANKS``
（脚本导出为 TP）个不同 worker 后标记为完成，后续重复不再输出。key 做归一化
（rank/TP/EP/NPU 编号、hex hash、数字/耗时/显存等变量折叠成 N），所以不同
rank 仅数值不同的同一模板也只留一份。已完成/未完成的 key 共用有界 LRU
（``MAX_SEEN``），内存恒定；原始日志保留全部行。

ERROR/CRITICAL 级别和 Traceback/异常文本永远原样输出（报错时各 rank 的消息
都看得到）。去重前的全量原始行另外落盘（``LOG_DEDUPE_RAW_DIR``）。
"""

import os
import re
import signal
import subprocess
import sys
from collections import OrderedDict

RAW_MAX_BYTES = 100 * 1024 * 1024
# 已完成/未完成消息 key 共用的 LRU 上限，避免去重表无限增长（内存恒定）。
MAX_SEEN = 65536
MISSING = object()
PREFIX_RE = re.compile(
    r"^\((Worker(?:_[A-Za-z0-9_]+)?|VllmWorker-\d+) pid=(\d+)\) (.*)$"
)
TS_RE = re.compile(r"\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:[.,]\d+)?")
# 跨 rank 只差 rank/NPU 编号、hash、耗时/显存数字的同一模板归一成同一个 key。
RANK_RE = re.compile(r"\b(?:TP|EP|DP|PP|PCP|ETP|DCP)?\s*rank\s*[=:]?\s*\d+(?:/\d+)?", re.I)
RANK_UNDERSCORE_RE = re.compile(r"\brank[_\s]+\d+(?:[_\s]+\d+)*", re.I)
TP_EP_RE = re.compile(r"\b(TP|EP)\d+\b", re.I)
NPU_RE = re.compile(r"\bNPU\s*\d+\b", re.I)
HEX_RE = re.compile(r"\b[0-9a-f]{8,}\b")
NUM_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?")


def normalize_key(msg: str) -> str:
    s = TS_RE.sub("", msg).strip()
    s = RANK_RE.sub("rank_N", s)
    s = RANK_UNDERSCORE_RE.sub("rank_N", s)
    s = TP_EP_RE.sub(lambda m: m.group(1).upper() + "N", s)
    s = NPU_RE.sub("NPU_N", s)
    s = HEX_RE.sub("H", s)
    s = NUM_RE.sub("N", s)
    return s.strip()


ERROR_RE = re.compile(
    r"Traceback \(most recent call last\)|"
    r"\b(?:ERROR|CRITICAL|FATAL)\b|"
    r"\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)\b"
)
# Python warnings 的 FutureWarning（triton/torch_npu 等第三方库弃用提示）：
# torch_npu 导入时在 warnings.filters 头部插入 once/FutureWarning，会盖掉
# PYTHONWARNINGS=ignore::FutureWarning；stdout 这里丢掉，raw 日志仍保留全量。
FUTURE_WARN_RE = re.compile(r":\s*FutureWarning:\s")
# 部署侧配置变量（hosts/.env、runtime.env）被 compose env_file 带进容器，
# vLLM 会对每个不认识的 VLLM_* 变量打一条 Unknown 警告；只静音这份固定名单。
DEPLOY_ENV_WARN_RE = re.compile(
    r"Unknown vLLM environment variable detected: "
    r"(?:VLLM_IMAGE|VLLM_ASCEND_BRANCH|VLLM_ASCEND_REPO|VLLM_ASCEND_PIN_REQUIRED|"
    r"VLLM_ASCEND_FETCH_PROXY|VLLM_FETCH_PROXY|VLLM_ASCEND_MC_GET_RETRIES|"
    r"VLLM_ASCEND_MC_GET_RETRY_BASE_MS)\b"
)


class RawLog:
    """全量原始行（去重前）落盘到宿主可见目录；超限轮转一份 .1。"""

    def __init__(self) -> None:
        self.path = ""
        self._fh = None
        raw_dir = os.environ.get("LOG_DEDUPE_RAW_DIR")
        if raw_dir is None:
            raw_dir = os.path.join(os.environ.get("HOME", "/root"), ".cache", "vllm-logs")
        if not raw_dir:
            return
        tag = os.environ.get("LOG_DEDUPE_TAG", "engine")
        try:
            os.makedirs(raw_dir, exist_ok=True)
            self.path = os.path.join(raw_dir, f"raw-{tag}-{os.getpid()}.log")
            self._fh = open(self.path, "a", encoding="utf-8", errors="replace")
        except OSError as exc:
            self.path = ""
            self._fh = None
            print(
                f"[log-dedupe] WARN: cannot open raw log in {raw_dir}: {exc}",
                file=sys.stderr,
                flush=True,
            )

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
    # 预期的 Worker 进程数（= TP，脚本导出 LOG_DEDUPE_RANKS；兜底 COMMON_TP）。
    try:
        ranks = int(os.environ.get("LOG_DEDUPE_RANKS") or os.environ.get("COMMON_TP") or 0)
    except ValueError:
        ranks = 0
    dedupe_enabled = ranks != 1
    # key -> 已见过该消息的 worker 身份集合；见过全部 ranks 个不同 worker 后
    # 置 None 标记完成（后续重复一律抑制）。整体按 LRU 限制在 MAX_SEEN 内。
    seen: OrderedDict[str, set[str] | None] = OrderedDict()
    suppressed = 0
    filtered_noise = 0
    skip_warning_source = False
    try:
        for raw in child.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\n")
            raw_log.write(line)
            if FUTURE_WARN_RE.search(line) or DEPLOY_ENV_WARN_RE.search(line):
                skip_warning_source = bool(FUTURE_WARN_RE.search(line))
                filtered_noise += 1
                continue
            if skip_warning_source:
                skip_warning_source = False
                if line[:1] in (" ", "\t"):
                    filtered_noise += 1
                    continue
            match = PREFIX_RE.match(line)
            if dedupe_enabled and match and not ERROR_RE.search(line):
                key = normalize_key(match.group(3))
                source = match.group(1)
                if source == "Worker":
                    source = f"Worker:{match.group(2)}"
                entry = seen.get(key, MISSING)
                if entry is not MISSING:
                    suppressed += 1
                    if entry is not None:
                        entry.add(source)
                        if ranks > 0 and len(entry) >= ranks:
                            seen[key] = None
                        seen.move_to_end(key)
                    continue
                seen[key] = {source}
                if len(seen) > MAX_SEEN:
                    seen.popitem(last=False)
            out.write(line + "\n")
            out.flush()
    finally:
        rc = child.wait()
        raw_log.close()
    if rc < 0:
        rc = 128 - rc  # 被信号终止时沿用 shell 的 128+N 约定
    if suppressed or filtered_noise:
        out.write(
            f"[log-dedupe] suppressed {suppressed} duplicate worker log line(s), "
            f"filtered {filtered_noise} noisy warning line(s)\n"
        )
        out.flush()
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
