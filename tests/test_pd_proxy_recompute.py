# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the PD proxy recompute retry guards."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

PROXY_PATH = Path(__file__).resolve().parents[1] / "shim" / "pd_proxy.py"


@pytest.fixture(scope="module")
def pd_proxy():
    spec = importlib.util.spec_from_file_location("pd_proxy_for_test", PROXY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_recompute_retry_limit_default(pd_proxy):
    assert pd_proxy.MAX_RECOMPUTE_RETRIES >= 1


def test_recompute_budget_never_negative(pd_proxy):
    # A late recompute can report more generated tokens than the original
    # budget; the retry must still ask for at least one token.
    assert pd_proxy.recompute_retry_budget(128, 0, 1) == 129
    assert pd_proxy.recompute_retry_budget(128, 120, 3) == 11
    assert pd_proxy.recompute_retry_budget(128, 999, 1) == 1
    assert pd_proxy.recompute_retry_budget(1, 0, 1) == 2


def test_recompute_budget_caps_retries(pd_proxy):
    max_retries = pd_proxy.MAX_RECOMPUTE_RETRIES
    for retry_count in range(1, max_retries + 1):
        budget = pd_proxy.recompute_retry_budget(128, 10, retry_count)
        assert budget is not None and budget >= 1
    # The next recompute signal terminates instead of looping forever.
    assert pd_proxy.recompute_retry_budget(128, 10, max_retries + 1) is None
