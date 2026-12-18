"""PD topology 协议/预算纯函数单元测试。"""
from __future__ import annotations

from gateway import config
from gateway.topologies import pd


def test_recompute_retry_limit_default():
    assert config.MAX_RECOMPUTE_RETRIES >= 1


def test_recompute_budget_never_negative():
    # A late recompute can report more generated tokens than the original
    # budget; the retry must still ask for at least one token.
    assert pd.recompute_retry_budget(128, 0, 1) == 129
    assert pd.recompute_retry_budget(128, 120, 3) == 11
    assert pd.recompute_retry_budget(128, 999, 1) == 1
    assert pd.recompute_retry_budget(1, 0, 1) == 2


def test_recompute_budget_caps_retries():
    max_retries = config.MAX_RECOMPUTE_RETRIES
    for retry_count in range(1, max_retries + 1):
        budget = pd.recompute_retry_budget(128, 10, retry_count)
        assert budget is not None and budget >= 1
    # The next recompute signal terminates instead of looping forever.
    assert pd.recompute_retry_budget(128, 10, max_retries + 1) is None


from gateway.config import GatewayConfig
from gateway.topologies.pd import (
    _set_recompute_prompt,
    build_prefill_request,
    startup_log_paths,
)


def test_recompute_retry_budget_respects_explicit_max_retries():
    assert pd.recompute_retry_budget(10, 0, 2, max_retries=2) == 12
    assert pd.recompute_retry_budget(10, 0, 3, max_retries=2) is None


def test_build_prefill_request_fields():
    payload = build_prefill_request(
        {
            "prompt": "p",
            "stream": True,
            "max_tokens": 32,
            "max_completion_tokens": 16,
            "min_tokens": 5,
            "stream_options": {"include_usage": True},
            "return_token_ids": True,
            "temperature": 0.1,
        }
    )
    assert payload["prompt"] == "p"
    assert payload["stream"] is False
    assert payload["max_tokens"] == 1
    assert payload["max_completion_tokens"] == 1
    assert payload["min_tokens"] == 1
    assert payload["temperature"] == 0.1
    assert payload["kv_transfer_params"] == {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    assert "stream_options" not in payload
    assert "return_token_ids" not in payload
    no_mct = build_prefill_request({"prompt": "p", "max_tokens": 5})
    assert "max_completion_tokens" not in no_mct


def test_set_recompute_prompt_str_list_chat_and_unsupported():
    req = {"prompt": "orig"}
    assert _set_recompute_prompt(req, "orig", "gen", False, None, None) is True
    assert req["prompt"] == "origgen"

    req2 = {"prompt": None}
    assert _set_recompute_prompt(req2, None, "gen", False, None, None) is True
    assert req2["prompt"] == "gen"

    class _Cap:
        token_ids = [7, 8]

    req3 = {"prompt": [1, 2]}
    assert _set_recompute_prompt(req3, [1, 2], "x", False, None, _Cap()) is True
    assert req3["prompt"] == [1, 2, 7, 8]
    req4 = {"prompt": [1, 2]}
    assert _set_recompute_prompt(req4, [1, 2], "x", False, None, None) is False
    req5 = {"prompt": {"weird": 1}}
    assert _set_recompute_prompt(req5, {"weird": 1}, "x", False, None, None) is False

    req6 = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}
    assert _set_recompute_prompt(req6, "u", "gen", True, 1, None) is True
    assert req6["messages"][0]["content"] == "s"
    assert req6["messages"][1]["content"] == "ugen"

    req7 = {"messages": [{"role": "user", "content": [{"type": "text", "text": "u"}]}]}
    assert _set_recompute_prompt(req7, [{"type": "text", "text": "u"}], "gen", True, 0, None) is True
    assert req7["messages"][0]["content"] == [
        {"type": "text", "text": "u"},
        {"type": "text", "text": "gen"},
    ]
    assert _set_recompute_prompt({"messages": []}, "", "gen", True, None, None) is False


def test_startup_log_paths_uses_injected_config():
    cfg = GatewayConfig(
        qwen36_prefill_log="/tmp/pf.log", qwen36_decode_log="/tmp/dc.log"
    )
    assert startup_log_paths(cfg) == (("Prefill", "/tmp/pf.log"), ("Decode", "/tmp/dc.log"))
