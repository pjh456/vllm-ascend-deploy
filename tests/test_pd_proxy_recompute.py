# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the PD topology recompute retry guards."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SHIM = Path(__file__).resolve().parents[1] / "shim"
if str(SHIM) not in sys.path:
    sys.path.insert(0, str(SHIM))

from gateway import config  # noqa: E402
from gateway.topologies import pd  # noqa: E402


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
