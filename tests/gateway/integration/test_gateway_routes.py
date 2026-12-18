"""Gateway FastAPI 路由接线与 ASGI 集成测试（无真实后端/网络）。"""
from __future__ import annotations

import json

from starlette.testclient import TestClient

from gateway.app import Gateway
from gateway.config import GatewayConfig
from gateway.contracts import BackendUnavailable
from gateway.sse import OutputEvent
from tests.helpers.backends import FakePassClient, FakeStreamResponse
from tests.helpers.gateway import FakeBackend, FakeTopology


def _client(topology=None, **cfg_overrides):
    topology = topology or FakeTopology()
    cfg = GatewayConfig(metrics_enabled=False, **cfg_overrides)
    gateway = Gateway(topology, cfg)
    return TestClient(gateway.build_app()), gateway, topology


def test_health_models_metrics_and_reset_routes():
    topology = FakeTopology(models_content=b'{"data":[{"id":"m"}]}')
    client, _, _ = _client(topology)
    with client as c:
        for path in ("/health", "/healthcheck"):
            resp = c.get(path)
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert data["mode"] == "fake"
            assert data["fake_ready"] is True
        models = c.get("/v1/models")
        assert models.status_code == 200
        assert models.content == b'{"data":[{"id":"m"}]}'
        assert c.get("/metrics").status_code == 404  # metrics_enabled=False
        reset = c.post("/reset_prefix_cache", params={"timeout": "1"})
        assert reset.status_code == 200

    assert topology.started and topology.closed
    assert topology.reset_calls == [{"timeout": "1"}]

    not_ready_client, _, _ = _client(FakeTopology(ready=False))
    with not_ready_client as c:
        resp = c.get("/healthcheck")
        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"

    bad_models, _, _ = _client(FakeTopology(models_error=BackendUnavailable("x")))
    with bad_models as c:
        resp = c.get("/v1/models")
        assert resp.status_code == 503
        assert "failed" in resp.json()["error"]

    failing_reset, _, _ = _client(FakeTopology(reset_failures=["h1"]))
    with failing_reset as c:
        resp = c.post("/reset_prefix_cache")
        assert resp.status_code == 500
        assert resp.json() == {"failed": ["h1"]}

    auth_client, _, _ = _client(FakeTopology(), reset_token="tok")
    with auth_client as c:
        assert c.post("/reset_prefix_cache").status_code == 401
        assert (
            c.post(
                "/reset_prefix_cache", headers={"Authorization": "Bearer tok"}
            ).status_code
            == 200
        )


def test_generation_routes_contract_errors_and_success():
    events = [
        OutputEvent(obj={"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    ]
    topology = FakeTopology(generation=events)
    client, _, _ = _client(topology)
    with client as c:
        resp = c.post("/v1/completions", json={"prompt": "p", "stream": False})
        assert resp.status_code == 200
        assert resp.headers["x-request-id"]
        assert json.loads(resp.content)["choices"][0]["message"]["content"] == "ok"
        chat = c.post("/v1/chat/completions", json={"messages": [{"content": "h"}]})
        assert chat.status_code == 200
        bad = c.post("/v1/completions", content=b"{bad", headers={"content-type": "application/json"})
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "invalid_json"

    too_big_client, _, _ = _client(FakeTopology(), max_body_bytes=2)
    with too_big_client as c:
        resp = c.post("/v1/completions", json={"prompt": "long"})
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "body_too_large"

    error_client, _, _ = _client(FakeTopology(open_error=BackendUnavailable("down")))
    with error_client as c:
        resp = c.post("/v1/completions", json={"prompt": "p"})
        assert resp.status_code == 502
        assert resp.json()["error"]["code"] == "backend_unavailable"


def test_generation_stream_via_asgi():
    events = [
        OutputEvent(obj={"choices": [{"delta": {"content": "hi"}}]}),
        OutputEvent(raw=b"data: [DONE]"),
    ]
    topology = FakeTopology(generation=events)
    client, _, _ = _client(topology)
    with client as c:
        resp = c.post("/v1/completions", json={"prompt": "p", "stream": True})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert b'"content"' in resp.content and b'"hi"' in resp.content
        assert b"[DONE]" in resp.content


def test_passthrough_routes_registered_explicitly():
    client_obj = FakePassClient(
        [
            FakeStreamResponse(status_code=200, content=b"tok", headers={"content-type": "application/json"}),
            FakeStreamResponse(status_code=200, content=b"model", headers={"content-type": "application/json"}),
        ]
    )
    topology = FakeTopology(backends={"single": FakeBackend("single", client=client_obj)})
    client, _, _ = _client(topology)
    with client as c:
        resp = c.post("/tokenize", json={"prompt": "x"})
        assert resp.status_code == 200
        assert resp.content == b"tok"
        resp2 = c.get("/v1/models/foo")
        assert resp2.status_code == 200
        assert resp2.content == b"model"
        unknown = c.get("/unknown")
        assert unknown.status_code == 404


def test_monitor_routes_via_asgi_and_auth():
    client, gateway, _ = _client(FakeTopology(), monitor_enabled=True, monitor_token="")
    with client as c:
        active = c.get("/monitor/active")
        assert active.status_code == 200
        assert active.json()["mode"] == "fake"
        assert c.get("/monitor/requests").status_code == 200
        assert c.get("/monitor/requests/nope").status_code == 404
        assert c.get("/monitor/stats").status_code == 200
        backends = c.get("/monitor/backends")
        assert backends.status_code == 200
        assert backends.json()["backends"][0]["role"] == "single"

    disabled_client, _, _ = _client(FakeTopology(), monitor_enabled=False)
    with disabled_client as c:
        assert c.get("/monitor/active").status_code == 404

    token_client, _, _ = _client(FakeTopology(), monitor_token="secret")
    with token_client as c:
        assert c.get("/monitor/active").status_code == 401
        assert (
            c.get("/monitor/active", headers={"Authorization": "Bearer secret"}).status_code
            == 200
        )
