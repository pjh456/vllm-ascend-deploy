"""Gateway 配置解析单元测试。"""
from __future__ import annotations

import socket

import pytest

from gateway import config


def test_load_settings_defaults():
    cfg = config.load_settings({})
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 8080
    assert cfg.max_recompute_retries == 3
    assert cfg.max_inflight == 0
    assert cfg.prefill_timeout_s == 1800.0
    assert cfg.connect_timeout_s == 10.0
    assert cfg.write_timeout_s == 60.0
    assert cfg.max_body_bytes == 64 * 1024 * 1024
    assert cfg.reset_token == ""
    assert cfg.openai_api_key == ""
    assert cfg.lb_proxy_log_file == "/tmp/pd_proxy.log"
    assert cfg.backend_check_timeout_s == 5.0
    assert cfg.backend_failures_before_down == 2
    assert cfg.backend_ready_interval_s == 15.0
    assert cfg.metrics_enabled is True
    assert cfg.capture_token_ids is False
    assert cfg.capture_dir == "/tmp/pd_capture"
    assert cfg.capture_max_bytes == 256 * 1024 * 1024
    assert cfg.capture_vocab_size == 248320
    assert cfg.repetition_watch is True
    assert cfg.repetition_dir == "/tmp/pd_repetition"
    assert cfg.repetition_scan_chars == 4000
    assert cfg.monitor_enabled is True
    assert cfg.monitor_token == ""
    assert cfg.monitor_history_size == 1024
    assert cfg.monitor_event_ring_size == 2048
    assert cfg.monitor_subscriber_queue_size == 256
    assert cfg.monitor_spool_dir == ""
    assert cfg.monitor_queue_size == 8192
    assert cfg.monitor_batch_size == 200
    assert cfg.monitor_flush_interval_s == 1.0
    assert cfg.monitor_spool_max_bytes == 64 * 1024 * 1024
    assert cfg.monitor_spool_max_events == 100000
    assert cfg.monitor_spool_ttl_s == 24 * 3600
    assert cfg.monitor_max_events_per_s == 0.0
    assert cfg.monitor_max_bytes_per_s == 0.0
    assert cfg.monitor_db_timeout_s == 2.0
    assert cfg.monitor_instance_id == socket.gethostname()
    assert cfg.qwen36_prefill_log == "/tmp/qwen36_pd_prefill.log"
    assert cfg.qwen36_decode_log == "/tmp/qwen36_pd_decode.log"


def test_load_settings_reads_env_values():
    env = {
        "PD_MAX_RECOMPUTE_RETRIES": "5",
        "PD_MAX_INFLIGHT": "32",
        "PD_PREFILL_TIMEOUT_S": "120.5",
        "PD_CONNECT_TIMEOUT_S": "2",
        "PD_WRITE_TIMEOUT_S": "9",
        "PD_MAX_BODY_BYTES": "1024",
        "PD_RESET_TOKEN": "reset-secret",
        "OPENAI_API_KEY": "sk-test",
        "LB_PROXY_LOG_FILE": "/tmp/gw.log",
        "PD_BACKEND_CHECK_TIMEOUT_S": "1.5",
        "PD_BACKEND_FAILURES_BEFORE_DOWN": "4",
        "PD_METRICS": "false",
        "PD_CAPTURE_TOKEN_IDS": "1",
        "PD_CAPTURE_DIR": "/data/capture",
        "PD_CAPTURE_STORE_PROMPT": "yes",
        "PD_CAPTURE_MAX_TEXT": "123",
        "PD_CAPTURE_MAX_BYTES": "128m",
        "PD_CAPTURE_VOCAB_SIZE": "1000",
        "PD_CAPTURE_MAX_TOKENS": "50",
        "PD_REPETITION_WATCH": "0",
        "PD_REPETITION_DIR": "/data/repeat",
        "PD_REPETITION_STORE_PROMPT": "true",
        "PD_REPETITION_SCAN_CHARS": "99",
        "PD_MONITOR": "off",
        "PD_MONITOR_TOKEN": "mon-secret",
        "PD_MONITOR_INSTANCE_ID": "inst-1",
        "PD_MONITOR_HISTORY_SIZE": "10",
        "PD_MONITOR_EVENT_RING_SIZE": "20",
        "PD_MONITOR_SUBSCRIBER_QUEUE_SIZE": "3",
        "PD_MONITOR_SPOOL_DIR": "/tmp/gw-events",
        "PD_MONITOR_QUEUE_SIZE": "7",
        "PD_MONITOR_BATCH_SIZE": "8",
        "PD_MONITOR_FLUSH_INTERVAL_S": "0.5",
        "PD_MONITOR_SPOOL_MAX_BYTES": "2g",
        "PD_MONITOR_SPOOL_MAX_EVENTS": "100",
        "PD_MONITOR_SPOOL_TTL": "12h",
        "PD_MONITOR_MAX_EVENTS_PER_S": "5",
        "PD_MONITOR_MAX_BYTES_PER_S": "6",
        "PD_MONITOR_DB_TIMEOUT_S": "3",
        "QWEN36_PREFILL_LOG": "/tmp/p.log",
        "QWEN36_DECODE_LOG": "/tmp/d.log",
    }
    cfg = config.load_settings(env)
    assert cfg.max_recompute_retries == 5
    assert cfg.max_inflight == 32
    assert cfg.prefill_timeout_s == 120.5
    assert cfg.connect_timeout_s == 2.0
    assert cfg.write_timeout_s == 9.0
    assert cfg.max_body_bytes == 1024
    assert cfg.reset_token == "reset-secret"
    assert cfg.openai_api_key == "sk-test"
    assert cfg.lb_proxy_log_file == "/tmp/gw.log"
    assert cfg.backend_check_timeout_s == 1.5
    assert cfg.backend_failures_before_down == 4
    assert cfg.metrics_enabled is False
    assert cfg.capture_token_ids is True
    assert cfg.capture_dir == "/data/capture"
    assert cfg.capture_store_prompt is True
    assert cfg.capture_max_text == 123
    assert cfg.capture_max_bytes == 128 * 1024**2
    assert cfg.capture_vocab_size == 1000
    assert cfg.capture_max_tokens == 50
    assert cfg.repetition_watch is False
    assert cfg.repetition_dir == "/data/repeat"
    assert cfg.repetition_store_prompt is True
    assert cfg.repetition_scan_chars == 99
    assert cfg.monitor_enabled is False
    assert cfg.monitor_token == "mon-secret"
    assert cfg.monitor_instance_id == "inst-1"
    assert cfg.monitor_history_size == 10
    assert cfg.monitor_event_ring_size == 20
    assert cfg.monitor_subscriber_queue_size == 3
    assert cfg.monitor_spool_dir == "/tmp/gw-events"
    assert cfg.monitor_queue_size == 7
    assert cfg.monitor_batch_size == 8
    assert cfg.monitor_flush_interval_s == 0.5
    assert cfg.monitor_spool_max_bytes == 2 * 1024**3
    assert cfg.monitor_spool_max_events == 100
    assert cfg.monitor_spool_ttl_s == 12 * 3600
    assert cfg.monitor_max_events_per_s == 5.0
    assert cfg.monitor_max_bytes_per_s == 6.0
    assert cfg.monitor_db_timeout_s == 3.0
    assert cfg.qwen36_prefill_log == "/tmp/p.log"
    assert cfg.qwen36_decode_log == "/tmp/d.log"


def test_monitor_instance_id_fallback_chain():
    assert config.load_settings({"HOST_ID": "host-a", "COMPOSE_PROJECT_NAME": "p"}).monitor_instance_id == "host-a"
    assert config.load_settings({"COMPOSE_PROJECT_NAME": "proj"}).monitor_instance_id == "proj"
    assert config.load_settings({"HOST_ID": " ", "COMPOSE_PROJECT_NAME": "proj"}).monitor_instance_id == "proj"


@pytest.mark.parametrize(
    "env",
    [
        {"PD_MAX_INFLIGHT": "abc"},
        {"PD_CONNECT_TIMEOUT_S": "xyz"},
        {"PD_MONITOR_SPOOL_MAX_BYTES": "bad"},
        {"PD_MONITOR_SPOOL_TTL": "bad"},
    ],
)
def test_load_settings_invalid_values_raise(env):
    with pytest.raises(ValueError):
        config.load_settings(env)


def test_parse_helpers_and_duration_units():
    assert config._parse_duration_text("30", 0) == 30.0
    assert config._parse_duration_text("2m", 0) == 120.0
    assert config._parse_duration_text("1d", 0) == 86400.0
    assert config._parse_size_text("1.5k") == 1536
    assert config._parse_bool("", True) is True
    assert config._parse_bool("0", True) is False


def test_module_level_aliases_read_current_env(monkeypatch):
    monkeypatch.setenv("PD_MAX_INFLIGHT", "11")
    assert config.MAX_INFLIGHT == 11
    with pytest.raises(AttributeError):
        getattr(config, "NOT_A_SETTING")
