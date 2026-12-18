"""网关配置：环境变量由 load_settings() 一次性读取为可注入的 GatewayConfig。"""
from __future__ import annotations

import os
import re
import socket
from dataclasses import dataclass
from typing import Mapping

_TRUE_VALUES = {"1", "true", "yes", "on"}


def _get(env: Mapping[str, str] | None, name: str, default: str = "") -> str:
    if env is None:
        return os.getenv(name, default)
    return env.get(name, default)


def _parse_int(raw: str, default: int, name: str = "") -> int:
    value = (raw or "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError as exc:
        label = f"环境变量 {name} " if name else ""
        raise ValueError(f"{label}必须是整数: {raw!r}") from exc


def _parse_float(raw: str, default: float, name: str = "") -> float:
    value = (raw or "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError as exc:
        label = f"环境变量 {name} " if name else ""
        raise ValueError(f"{label}必须是数字: {raw!r}") from exc


def _parse_bool(raw: str, default: bool) -> bool:
    value = (raw or "").strip().lower()
    if not value:
        return default
    return value in _TRUE_VALUES


def _parse_size_text(raw: str, name: str = "") -> int:
    value = (raw or "").strip()
    match = re.match(r"^(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?$", value, re.I)
    if not match:
        label = f"环境变量 {name} " if name else ""
        raise ValueError(f"{label}大小格式非法: {raw!r}")
    scale = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}[
        match.group(2).lower()
    ]
    return int(float(match.group(1)) * scale)


def _parse_duration_text(raw: str, default: float, name: str = "") -> float:
    value = (raw or "").strip()
    if not value:
        return default
    match = re.match(r"^(\d+(?:\.\d+)?)\s*([smhd]?)$", value, re.I)
    if not match:
        try:
            return float(value)
        except ValueError as exc:
            label = f"环境变量 {name} " if name else ""
            raise ValueError(f"{label}时长格式非法: {raw!r}") from exc
    scale = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[
        match.group(2).lower()
    ]
    return float(match.group(1)) * scale


# 兼容旧调用：模块级辅助函数按当前进程环境解析。
def _int(name: str, default: int) -> int:
    return _parse_int(os.getenv(name, ""), default, name)


def _float(name: str, default: float) -> float:
    return _parse_float(os.getenv(name, ""), default, name)


def _bool(name: str, default: bool) -> bool:
    return _parse_bool(os.getenv(name, ""), default)


def _size(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return _parse_size_text(raw, name)


@dataclass
class GatewayConfig:
    """单个 gateway 实例的全部运行参数（CLI、环境变量均汇总到这里）。"""

    # CLI / 进程入口
    host: str = "0.0.0.0"
    port: int = 8080
    max_retries: int = 3
    retry_delay: float = 0.001
    # Prefill retries must wait out an in-flight KV publication (-3007
    # UNLOCKED). Decode transport retries keep the fast delay.
    prefill_retry_delay: float = 0.001
    backend_check_interval: float = 15.0
    log_level: str = "INFO"

    # --- 请求编排 -----------------------------------------------------------
    # D 侧 KV 传输失败会把请求打回 P 重算。proxy 对所有重试复用同一个 request_id,
    # 所以必须在上限处终止，否则一次持续性失败会无限重 prefill。
    max_recompute_retries: int = 3
    # 0 = 不限制；>0 时超出直接 429，给 P/D 做背压，避免压测把 HBM 撑爆。
    max_inflight: int = 0
    # prefill 的总时长上限；decode 不设读超时。
    prefill_timeout_s: float = 1800.0
    connect_timeout_s: float = 10.0
    write_timeout_s: float = 60.0
    # 单请求 body 上限，避免误传超大 JSON 把事件循环拖死。
    max_body_bytes: int = 64 * 1024 * 1024
    # 可选：/reset_prefix_cache 的 Bearer token；未设置时不鉴权。
    reset_token: str = ""
    # 可选：转发给后端的 OpenAI API key。
    openai_api_key: str = ""
    lb_proxy_log_file: str = "/tmp/pd_proxy.log"

    # --- 健康检查 -----------------------------------------------------------
    backend_check_timeout_s: float = 5.0
    # 连续失败 N 次才摘除，避免长 prefill 期间 /models 短暂超时导致 503 抖动。
    backend_failures_before_down: int = 2
    backend_ready_interval_s: float = 15.0

    # --- 指标 -----------------------------------------------------------------
    metrics_enabled: bool = True

    # --- 输出捕获（调试用，默认关闭）-----------------------------------------
    capture_token_ids: bool = False
    capture_dir: str = "/tmp/pd_capture"
    capture_store_prompt: bool = False
    capture_max_text: int = 200000
    capture_max_bytes: int = 256 * 1024 * 1024
    capture_vocab_size: int = 248320
    capture_max_tokens: int = 200000

    # --- 结巴/重复现场记录 ----------------------------------------------------
    repetition_watch: bool = True
    repetition_dir: str = "/tmp/pd_repetition"
    repetition_store_prompt: bool = False
    repetition_scan_chars: int = 4000

    # --- 监控接口与事件生命周期 ------------------------------------------------
    monitor_enabled: bool = True
    monitor_token: str = ""
    monitor_instance_id: str = ""
    monitor_history_size: int = 1024
    monitor_event_ring_size: int = 2048
    monitor_subscriber_queue_size: int = 256
    monitor_spool_dir: str = ""
    monitor_queue_size: int = 8192
    monitor_batch_size: int = 200
    monitor_flush_interval_s: float = 1.0
    monitor_spool_max_bytes: int = 64 * 1024 * 1024
    monitor_spool_max_events: int = 100000
    monitor_spool_ttl_s: float = 24 * 3600
    monitor_max_events_per_s: float = 0.0
    monitor_max_bytes_per_s: float = 0.0
    monitor_db_timeout_s: float = 2.0

    # --- 拓扑启动日志 tail -----------------------------------------------------
    qwen36_prefill_log: str = "/tmp/qwen36_pd_prefill.log"
    qwen36_decode_log: str = "/tmp/qwen36_pd_decode.log"


def load_settings(env: Mapping[str, str] | None = None) -> GatewayConfig:
    """从环境变量读取一次全部网关参数；env 为空时读 os.environ。"""
    instance_id = (
        (_get(env, "PD_MONITOR_INSTANCE_ID") or "").strip()
        or (_get(env, "HOST_ID") or "").strip()
        or (_get(env, "COMPOSE_PROJECT_NAME") or "").strip()
        or socket.gethostname()
    )
    return GatewayConfig(
        max_recompute_retries=_parse_int(
            _get(env, "PD_MAX_RECOMPUTE_RETRIES"), 3, "PD_MAX_RECOMPUTE_RETRIES"
        ),
        max_inflight=_parse_int(_get(env, "PD_MAX_INFLIGHT"), 0, "PD_MAX_INFLIGHT"),
        prefill_timeout_s=_parse_float(
            _get(env, "PD_PREFILL_TIMEOUT_S"), 1800.0, "PD_PREFILL_TIMEOUT_S"
        ),
        connect_timeout_s=_parse_float(
            _get(env, "PD_CONNECT_TIMEOUT_S"), 10.0, "PD_CONNECT_TIMEOUT_S"
        ),
        write_timeout_s=_parse_float(
            _get(env, "PD_WRITE_TIMEOUT_S"), 60.0, "PD_WRITE_TIMEOUT_S"
        ),
        max_body_bytes=_parse_int(
            _get(env, "PD_MAX_BODY_BYTES"), 64 * 1024 * 1024, "PD_MAX_BODY_BYTES"
        ),
        reset_token=_get(env, "PD_RESET_TOKEN", ""),
        openai_api_key=_get(env, "OPENAI_API_KEY", ""),
        lb_proxy_log_file=_get(env, "LB_PROXY_LOG_FILE", "/tmp/pd_proxy.log"),
        backend_check_timeout_s=_parse_float(
            _get(env, "PD_BACKEND_CHECK_TIMEOUT_S"), 5.0, "PD_BACKEND_CHECK_TIMEOUT_S"
        ),
        backend_failures_before_down=_parse_int(
            _get(env, "PD_BACKEND_FAILURES_BEFORE_DOWN"),
            2,
            "PD_BACKEND_FAILURES_BEFORE_DOWN",
        ),
        metrics_enabled=_parse_bool(_get(env, "PD_METRICS"), True),
        capture_token_ids=_parse_bool(_get(env, "PD_CAPTURE_TOKEN_IDS"), False),
        capture_dir=_get(env, "PD_CAPTURE_DIR", "/tmp/pd_capture"),
        capture_store_prompt=_parse_bool(_get(env, "PD_CAPTURE_STORE_PROMPT"), False),
        capture_max_text=_parse_int(
            _get(env, "PD_CAPTURE_MAX_TEXT"), 200000, "PD_CAPTURE_MAX_TEXT"
        ),
        capture_max_bytes=_parse_size_text(
            _get(env, "PD_CAPTURE_MAX_BYTES") or str(256 * 1024 * 1024),
            "PD_CAPTURE_MAX_BYTES",
        ),
        capture_vocab_size=_parse_int(
            _get(env, "PD_CAPTURE_VOCAB_SIZE"), 248320, "PD_CAPTURE_VOCAB_SIZE"
        ),
        capture_max_tokens=_parse_int(
            _get(env, "PD_CAPTURE_MAX_TOKENS"), 200000, "PD_CAPTURE_MAX_TOKENS"
        ),
        repetition_watch=_parse_bool(_get(env, "PD_REPETITION_WATCH"), True),
        repetition_dir=_get(env, "PD_REPETITION_DIR", "/tmp/pd_repetition"),
        repetition_store_prompt=_parse_bool(
            _get(env, "PD_REPETITION_STORE_PROMPT"), False
        ),
        repetition_scan_chars=_parse_int(
            _get(env, "PD_REPETITION_SCAN_CHARS"), 4000, "PD_REPETITION_SCAN_CHARS"
        ),
        monitor_enabled=_parse_bool(_get(env, "PD_MONITOR"), True),
        monitor_token=_get(env, "PD_MONITOR_TOKEN", ""),
        monitor_instance_id=instance_id,
        monitor_history_size=_parse_int(
            _get(env, "PD_MONITOR_HISTORY_SIZE"), 1024, "PD_MONITOR_HISTORY_SIZE"
        ),
        monitor_event_ring_size=_parse_int(
            _get(env, "PD_MONITOR_EVENT_RING_SIZE"), 2048, "PD_MONITOR_EVENT_RING_SIZE"
        ),
        monitor_subscriber_queue_size=_parse_int(
            _get(env, "PD_MONITOR_SUBSCRIBER_QUEUE_SIZE"),
            256,
            "PD_MONITOR_SUBSCRIBER_QUEUE_SIZE",
        ),
        monitor_spool_dir=_get(env, "PD_MONITOR_SPOOL_DIR", "").strip(),
        monitor_queue_size=_parse_int(
            _get(env, "PD_MONITOR_QUEUE_SIZE"), 8192, "PD_MONITOR_QUEUE_SIZE"
        ),
        monitor_batch_size=_parse_int(
            _get(env, "PD_MONITOR_BATCH_SIZE"), 200, "PD_MONITOR_BATCH_SIZE"
        ),
        monitor_flush_interval_s=_parse_float(
            _get(env, "PD_MONITOR_FLUSH_INTERVAL_S"), 1.0, "PD_MONITOR_FLUSH_INTERVAL_S"
        ),
        monitor_spool_max_bytes=_parse_size_text(
            _get(env, "PD_MONITOR_SPOOL_MAX_BYTES") or "64m",
            "PD_MONITOR_SPOOL_MAX_BYTES",
        ),
        monitor_spool_max_events=_parse_int(
            _get(env, "PD_MONITOR_SPOOL_MAX_EVENTS"),
            100000,
            "PD_MONITOR_SPOOL_MAX_EVENTS",
        ),
        monitor_spool_ttl_s=_parse_duration_text(
            _get(env, "PD_MONITOR_SPOOL_TTL") or str(24 * 3600),
            24 * 3600,
            "PD_MONITOR_SPOOL_TTL",
        ),
        monitor_max_events_per_s=_parse_float(
            _get(env, "PD_MONITOR_MAX_EVENTS_PER_S"), 0.0, "PD_MONITOR_MAX_EVENTS_PER_S"
        ),
        monitor_max_bytes_per_s=_parse_float(
            _get(env, "PD_MONITOR_MAX_BYTES_PER_S"), 0.0, "PD_MONITOR_MAX_BYTES_PER_S"
        ),
        monitor_db_timeout_s=_parse_float(
            _get(env, "PD_MONITOR_DB_TIMEOUT_S"), 2.0, "PD_MONITOR_DB_TIMEOUT_S"
        ),
        qwen36_prefill_log=_get(
            env, "QWEN36_PREFILL_LOG", "/tmp/qwen36_pd_prefill.log"
        ),
        qwen36_decode_log=_get(
            env, "QWEN36_DECODE_LOG", "/tmp/qwen36_pd_decode.log"
        ),
    )


# 旧模块级常量的兼容访问（按当前环境惰性解析，避免导入期失败）。
_MODULE_ALIASES = {
    "MAX_RECOMPUTE_RETRIES": "max_recompute_retries",
    "MAX_INFLIGHT": "max_inflight",
    "PREFILL_TIMEOUT_S": "prefill_timeout_s",
    "CONNECT_TIMEOUT_S": "connect_timeout_s",
    "WRITE_TIMEOUT_S": "write_timeout_s",
    "MAX_BODY_BYTES": "max_body_bytes",
    "RESET_TOKEN": "reset_token",
    "BACKEND_CHECK_TIMEOUT_S": "backend_check_timeout_s",
    "BACKEND_FAILURES_BEFORE_DOWN": "backend_failures_before_down",
    "METRICS_ENABLED": "metrics_enabled",
    "CAPTURE_TOKEN_IDS": "capture_token_ids",
    "CAPTURE_DIR": "capture_dir",
    "CAPTURE_STORE_PROMPT": "capture_store_prompt",
    "CAPTURE_MAX_TEXT": "capture_max_text",
    "CAPTURE_MAX_BYTES": "capture_max_bytes",
    "CAPTURE_VOCAB_SIZE": "capture_vocab_size",
    "CAPTURE_MAX_TOKENS": "capture_max_tokens",
    "REPETITION_WATCH": "repetition_watch",
    "REPETITION_DIR": "repetition_dir",
    "REPETITION_STORE_PROMPT": "repetition_store_prompt",
    "REPETITION_SCAN_CHARS": "repetition_scan_chars",
    "MONITOR_ENABLED": "monitor_enabled",
    "MONITOR_TOKEN": "monitor_token",
    "MONITOR_HISTORY_SIZE": "monitor_history_size",
    "MONITOR_EVENT_RING_SIZE": "monitor_event_ring_size",
    "MONITOR_SUBSCRIBER_QUEUE_SIZE": "monitor_subscriber_queue_size",
    "MONITOR_SPOOL_DIR": "monitor_spool_dir",
    "MONITOR_QUEUE_SIZE": "monitor_queue_size",
    "MONITOR_BATCH_SIZE": "monitor_batch_size",
    "MONITOR_FLUSH_INTERVAL_S": "monitor_flush_interval_s",
    "MONITOR_SPOOL_MAX_BYTES": "monitor_spool_max_bytes",
    "MONITOR_SPOOL_MAX_EVENTS": "monitor_spool_max_events",
    "MONITOR_SPOOL_TTL_S": "monitor_spool_ttl_s",
    "MONITOR_MAX_EVENTS_PER_S": "monitor_max_events_per_s",
    "MONITOR_MAX_BYTES_PER_S": "monitor_max_bytes_per_s",
    "MONITOR_DB_TIMEOUT_S": "monitor_db_timeout_s",
}


def __getattr__(name: str):
    field_name = _MODULE_ALIASES.get(name)
    if field_name is not None:
        return getattr(load_settings(), field_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
