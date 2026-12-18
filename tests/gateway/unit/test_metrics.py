"""Metrics 门面单元测试。"""
from __future__ import annotations

from gateway import metrics


def test_disabled_metrics_are_noops():
    m = metrics.Metrics(enabled=False)
    m.observe_request("/completions", True, 200, 0.1, 0.01, 0.02)
    m.set_inflight(3)
    m.set_backend_ready("decode", True)
    m.set_active_requests("pd", 2)
    m.observe_completion("pd", 10, 5, 3, 0.3)
    assert m.render() is None


def test_enabled_metrics_do_not_raise_and_render_optional():
    m = metrics.Metrics(enabled=True)
    m.observe_request("/completions", False, 200, 0.1)
    m.set_inflight(0)
    m.set_backend_ready("single", False)
    m.set_active_requests("single", 0)
    m.observe_completion("single", None, 0, None, None)
    rendered = m.render()
    if metrics._AVAILABLE:
        assert rendered is not None
        assert isinstance(rendered[0], bytes)
    else:
        assert rendered is None


def test_module_level_helpers_accept_enabled_flag():
    metrics.observe_request("/completions", True, 200, enabled=False)
    metrics.set_inflight(1, enabled=False)
    metrics.set_backend_ready("single", True, enabled=False)
    metrics.set_active_requests("single", 1, enabled=False)
    metrics.observe_completion("single", 1, 1, 1, 1.0, enabled=False)
    assert metrics.render(enabled=False) is None
