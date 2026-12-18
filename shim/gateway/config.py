"""网关配置：环境变量在进程启动时读取一次，命令行参数由入口解析。"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


# --- 请求编排 ---------------------------------------------------------------
# D 侧 KV 传输失败会把请求打回 P 重算。proxy 对所有重试复用同一个 request_id,
# 所以必须在上限处终止，否则一次持续性失败会无限重 prefill。
MAX_RECOMPUTE_RETRIES = _int("PD_MAX_RECOMPUTE_RETRIES", 3)
# 0 = 不限制；>0 时超出直接 429，给 P/D 做背压，避免压测把 HBM 撑爆。
MAX_INFLIGHT = _int("PD_MAX_INFLIGHT", 0)
# prefill 的总时长上限（200k prompt 也远小于这个值）；decode 不设读超时。
PREFILL_TIMEOUT_S = _float("PD_PREFILL_TIMEOUT_S", 1800.0)
CONNECT_TIMEOUT_S = _float("PD_CONNECT_TIMEOUT_S", 10.0)
WRITE_TIMEOUT_S = _float("PD_WRITE_TIMEOUT_S", 60.0)
# 单请求 body 上限，避免误传超大 JSON 把事件循环拖死。
MAX_BODY_BYTES = _int("PD_MAX_BODY_BYTES", 64 * 1024 * 1024)
# 可选：/reset_prefix_cache 的 Bearer token；未设置时保持原行为（不鉴权）。
RESET_TOKEN = os.getenv("PD_RESET_TOKEN", "")

# --- 健康检查 ---------------------------------------------------------------
BACKEND_CHECK_TIMEOUT_S = _float("PD_BACKEND_CHECK_TIMEOUT_S", 5.0)
# 连续失败 N 次才摘除，避免长 prefill 期间 /models 短暂超时导致 503 抖动。
BACKEND_FAILURES_BEFORE_DOWN = _int("PD_BACKEND_FAILURES_BEFORE_DOWN", 2)

# --- 指标 -------------------------------------------------------------------
METRICS_ENABLED = _bool("PD_METRICS", True)

# --- 输出捕获（调试用，默认关闭） -------------------------------------------
CAPTURE_TOKEN_IDS = _bool("PD_CAPTURE_TOKEN_IDS", False)
CAPTURE_DIR = os.getenv("PD_CAPTURE_DIR", "/tmp/pd_capture")
CAPTURE_STORE_PROMPT = _bool("PD_CAPTURE_STORE_PROMPT", False)
CAPTURE_MAX_TEXT = _int("PD_CAPTURE_MAX_TEXT", 200000)
CAPTURE_MAX_BYTES = _int("PD_CAPTURE_MAX_BYTES", 256 * 1024 * 1024)
CAPTURE_VOCAB_SIZE = _int("PD_CAPTURE_VOCAB_SIZE", 248320)
# 上限只用于限制长输出/高并发下的常驻内存，记录本身仍按 CAPTURE_MAX_TEXT 截断。
CAPTURE_MAX_TOKENS = _int("PD_CAPTURE_MAX_TOKENS", 200000)

# --- 结巴/重复现场记录 ------------------------------------------------------
REPETITION_WATCH = _bool("PD_REPETITION_WATCH", True)
REPETITION_DIR = os.getenv("PD_REPETITION_DIR", "/tmp/pd_repetition")
REPETITION_STORE_PROMPT = _bool("PD_REPETITION_STORE_PROMPT", False)
# 只扫尾部，避免长输出在高并发下阻塞事件循环。
REPETITION_SCAN_CHARS = _int("PD_REPETITION_SCAN_CHARS", 4000)


def _size(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    match = re.match(r"^(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?$", raw, re.I)
    if not match:
        raise ValueError(f"{name} 大小格式非法: {raw!r}")
    scale = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}[
        match.group(2).lower()
    ]
    return int(float(match.group(1)) * scale)


# --- 监控接口与事件生命周期 ---------------------------------------------------
# 只读 /monitor/* 接口默认开启；设置 PD_MONITOR_TOKEN 后要求 Bearer 鉴权。
MONITOR_ENABLED = _bool("PD_MONITOR", True)
MONITOR_TOKEN = os.getenv("PD_MONITOR_TOKEN", "")
MONITOR_HISTORY_SIZE = _int("PD_MONITOR_HISTORY_SIZE", 1024)
MONITOR_EVENT_RING_SIZE = _int("PD_MONITOR_EVENT_RING_SIZE", 2048)
MONITOR_SUBSCRIBER_QUEUE_SIZE = _int("PD_MONITOR_SUBSCRIBER_QUEUE_SIZE", 256)
# 本地 spool：为空表示关闭（仅内存历史 + HTTP/SSE）；配置目录后启用 SQLite WAL。
MONITOR_SPOOL_DIR = os.getenv("PD_MONITOR_SPOOL_DIR", "").strip()
MONITOR_QUEUE_SIZE = _int("PD_MONITOR_QUEUE_SIZE", 8192)
MONITOR_BATCH_SIZE = _int("PD_MONITOR_BATCH_SIZE", 200)
MONITOR_FLUSH_INTERVAL_S = _float("PD_MONITOR_FLUSH_INTERVAL_S", 1.0)
MONITOR_SPOOL_MAX_BYTES = _size("PD_MONITOR_SPOOL_MAX_BYTES", 64 * 1024 * 1024)
MONITOR_SPOOL_MAX_EVENTS = _int("PD_MONITOR_SPOOL_MAX_EVENTS", 100000)
MONITOR_SPOOL_TTL_S = _float("PD_MONITOR_SPOOL_TTL", 24 * 3600)
MONITOR_MAX_EVENTS_PER_S = _float("PD_MONITOR_MAX_EVENTS_PER_S", 0.0)
MONITOR_MAX_BYTES_PER_S = _float("PD_MONITOR_MAX_BYTES_PER_S", 0.0)
MONITOR_DB_TIMEOUT_S = _float("PD_MONITOR_DB_TIMEOUT_S", 2.0)


@dataclass
class GatewayConfig:
    """单个 gateway 实例的运行参数。"""

    host: str = "0.0.0.0"
    port: int = 8080
    max_retries: int = 3
    retry_delay: float = 0.001
    # Prefill retries must wait out an in-flight KV publication (-3007
    # UNLOCKED). Decode transport retries keep the fast delay.
    prefill_retry_delay: float = 0.001
    backend_check_interval: float = 15.0
    log_level: str = "INFO"
