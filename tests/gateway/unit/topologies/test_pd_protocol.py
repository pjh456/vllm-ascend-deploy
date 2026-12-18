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
