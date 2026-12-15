#!/usr/bin/env python3
"""把多 rank / 多进程的重复日志去重成一份。

用法：log_dedupe.py -- <command> [args...]

vLLM 每个 TP rank 起一个 Worker_* 进程，会打印相同或仅数值不同（rank/NPU 编号、
耗时、显存、端口、pid/tid 等）的日志；部分 C++ 组件 / vllm-ascend logger 甚至
不带进程前缀。本脚本作为 supervisor 以合并后的 stdout/stderr 运行引擎、转发
信号并传递退出码。

去重规则：
- 对**所有**行（不只带 Worker 前缀的行）归一化：去掉进程前缀/时间戳/pid-tid，
  把 rank/TP/EP/NPU 编号、数字折叠为 N；以归一化后的 key 维护有界 LRU
  （``MAX_SEEN``）：首次出现输出，重复行抑制。不再按 rank 次数删除 key——删除
  会让反复打印的同一行在下一轮重新漏出，且无前缀日志（vllm-ascend logger、
  C++ 组件、tqdm）没有 rank 标识；有界 LRU 已保证内存恒定。
- tqdm 进度条（``Multi-thread loading shards`` / ``Capturing ...`` / JIT warmup）
  从 stdout 过滤（raw 日志保留）。
- Python ``FutureWarning`` 与其源码行、部署侧 ``VLLM_*`` 配置变量触发的
  ``Unknown vLLM environment variable detected`` 警告过滤。
- ERROR/CRITICAL/Traceback/异常文本、访问日志/请求日志/吞吐统计永远原样输出。

去重前的全量原始行另外落盘（``LOG_DEDUPE_RAW_DIR``）。
"""

import hashlib
import os
import re
import signal
import subprocess
import sys
from collections import OrderedDict

RAW_MAX_BYTES = 100 * 1024 * 1024
# 归一化 key 的有界 LRU：内存恒定，超限淘汰最旧 key。
MAX_SEEN = 65536

PROC_PREFIX_RE = re.compile(r"^\([^)\r\n]*\s+pid=\d+\)\s*")
ISO_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?")
TS_RE = re.compile(r"\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:[.,]\d+)?")
WHEEL_TS_RE = re.compile(r"\[[WIE]\d{4} [^\]\r\n]*\]")
PID_TID_RE = re.compile(r"\[\d+-\d+\]")
GLOG_TS_RE = re.compile(r"^[WIE]\d{4} \d{2}:\d{2}:\d{2}\.\d+\s+\d+\s+")
# 跨 rank 只差 rank/NPU 编号、耗时/显存数字的同一模板归一成同一个 key。
RANK_RE = re.compile(r"\b(?:TP|EP|DP|PP|PCP|ETP|DCP)?\s*rank\s*[=:]?\s*\d+(?:/\d+)?", re.I)
RANK_UNDERSCORE_RE = re.compile(r"\brank[_\s]+\d+(?:[_\s]+\d+)*", re.I)
WORKER_TP_RE = re.compile(r"Worker_TP\d+_EP\d+", re.I)
TP_EP_RE = re.compile(r"\b(TP|EP)\d+\b", re.I)
NPU_RE = re.compile(r"\bNPU\s*\d+\b", re.I)
NUM_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?")
# tqdm 进度条：匹配到 "... [elapsed<remaining, rate]" 结束，可能粘着下一条日志。
TQDM_RE = re.compile(r"^.*?\|\s*\d+/\d+\s*\[[^\]\r\n]*\]\s*")
TQDM_RATE_RE = re.compile(r"(?:it/s|s/it|kernel/s|B/s|/s)")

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
# 访问日志 / 请求日志 / 吞吐统计（每次请求不同）永远放行，不参与去重。
NO_DEDUPE_RE = re.compile(
    r'"\s*(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+/'
    r'|HTTP/1\.[01]"'
    r'|\brequest_id\b|\breq[=:]'
    r'|\btokens?/s\b',
    re.I,
)


def normalize_key(line: str) -> str:
    s = PROC_PREFIX_RE.sub("", line)
    s = ISO_TS_RE.sub("", s)
    s = TS_RE.sub("", s)
    s = WHEEL_TS_RE.sub("[WLOG]", s)
    s = GLOG_TS_RE.sub("GLOG ", s)
    s = PID_TID_RE.sub("[PID]", s)
    s = RANK_RE.sub("rank_N", s)
    s = RANK_UNDERSCORE_RE.sub("rank_N", s)
    s = WORKER_TP_RE.sub("Worker_TPN_EPN", s)
    s = TP_EP_RE.sub(lambda m: m.group(1).upper() + "N", s)
    s = NPU_RE.sub("NPU_N", s)
    s = NUM_RE.sub("N", s)
    return s.strip()


def digest_key(line: str) -> bytes:
    """把归一化 key 压成固定 16 字节摘要：即使日志行很长，LRU 内存也有硬上限。"""
    norm = normalize_key(line)
    return hashlib.blake2b(norm.encode("utf-8", "replace"), digest_size=16).digest()


def strip_progress(seg: str) -> tuple[str, bool]:
    """若 seg 以 tqdm 进度条开头，返回剩余文本与是否命中进度条。"""
    m = TQDM_RE.match(seg)
    if m and TQDM_RATE_RE.search(m.group(0)):
        return seg[m.end():], True
    return seg, False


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
    seen: OrderedDict[bytes, None] = OrderedDict()
    suppressed = 0
    filtered_noise = 0
    skip_warning_source = False
    try:
        for raw in child.stdout:
            chunk = raw.decode("utf-8", "replace").rstrip("\n")
            raw_log.write(chunk)
            # tqdm 用 \r 刷新进度，chunk 里可能有多段甚至粘着下一条日志；
            # 逐段处理，进度段丢弃，粘在后面的真实日志继续走过滤/去重。
            for seg in chunk.split("\r"):
                if not seg:
                    continue
                line, was_progress = strip_progress(seg)
                if was_progress:
                    filtered_noise += 1
                    if not line:
                        continue
                if FUTURE_WARN_RE.search(line) or DEPLOY_ENV_WARN_RE.search(line):
                    skip_warning_source = bool(FUTURE_WARN_RE.search(line))
                    filtered_noise += 1
                    continue
                if skip_warning_source:
                    skip_warning_source = False
                    if line[:1] in (" ", "\t"):
                        filtered_noise += 1
                        continue
                if not line.strip():
                    out.write(line + "\n")
                    out.flush()
                    continue
                if ERROR_RE.search(line) or NO_DEDUPE_RE.search(line):
                    out.write(line + "\n")
                    out.flush()
                    continue
                key = digest_key(line)
                if key in seen:
                    suppressed += 1
                    seen.move_to_end(key)
                    continue
                seen[key] = None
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
            f"[log-dedupe] suppressed {suppressed} duplicate log line(s), "
            f"filtered {filtered_noise} noisy line(s)\n"
        )
        out.flush()
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
