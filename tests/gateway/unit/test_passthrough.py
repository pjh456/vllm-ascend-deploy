"""透传路由决策、header 过滤与 fan-out 行为单元测试。"""
from __future__ import annotations

import asyncio
import json

import httpx

from gateway.app import Gateway
from gateway.config import GatewayConfig
from gateway.contracts import PassthroughRoute
from gateway.routes import passthrough as passthrough_routes
from tests.helpers.backends import FakePassClient, FakeStreamResponse
from tests.helpers.gateway import FakeBackend, FakeTopology, make_pd_gateway, make_single_gateway
from tests.helpers.http import body_of, get_request, make_request


def test_passthrough_routes_are_explicit_per_topology():
    _, pd_topo = make_pd_gateway()
    _, single_topo = make_single_gateway()

    assert single_topo.route_passthrough("POST", "/tokenize").backends == ("single",)
    assert single_topo.route_passthrough("POST", "/start_profile").backends == ("single",)
    assert pd_topo.route_passthrough("POST", "/tokenize").backends == ("decode", "prefill")
    assert pd_topo.route_passthrough("POST", "/start_profile").aggregate == "all"
    assert not single_topo.route_passthrough("GET", "/unknown").supported


def test_passthrough_headers_filter_hop_by_hop_and_inject_api_key():
    client = FakePassClient([])
    topology = FakeTopology(backends={"single": FakeBackend(client=client)})
    gateway = Gateway(topology, GatewayConfig(openai_api_key="sk-key"))
    request = make_request(
        {"x": 1},
        headers={
            "Host": "example.com",
            "Connection": "keep-alive",
            "Content-Length": "99",
            "X-Custom": "yes",
        },
    )
    headers = passthrough_routes.passthrough_headers(gateway, request)
    assert headers == {"content-type": "application/json", "x-custom": "yes", "Authorization": "Bearer sk-key"}

    request2 = make_request({"x": 1}, headers={"Authorization": "Bearer client"})
    headers2 = passthrough_routes.passthrough_headers(gateway, request2)
    assert any(
        k.lower() == "authorization" and v == "Bearer client"
        for k, v in headers2.items()
    )


def test_handle_passthrough_unsupported_returns_404():
    async def run():
        topology = FakeTopology()
        gateway = Gateway(topology, GatewayConfig())
        response = await passthrough_routes.handle_passthrough(
            gateway, make_request({"x": 1}, path="/unknown")
        )
        assert response.status_code == 404
        assert json.loads(response.body) == {"detail": "Not Found"}

    asyncio.run(run())


def test_passthrough_first_fallback_success_stream_and_headers():
    async def run():
        resp1 = FakeStreamResponse(status_code=503, content=b"busy")
        resp2 = FakeStreamResponse(
            status_code=200,
            chunks=[b"he", b"llo"],
            headers={"content-type": "text/plain"},
        )
        client = FakePassClient([resp1, resp2])
        topology = FakeTopology(
            backends={
                "a": FakeBackend("a", client=client),
                "b": FakeBackend("b", client=client),
            },
            passthrough_route=PassthroughRoute(backends=("a", "b"), aggregate="first"),
        )
        gateway = Gateway(topology, GatewayConfig(openai_api_key="sk"))
        response = await passthrough_routes.handle_passthrough(
            gateway,
            make_request({"q": 1}, path="/tokenize", query_string="x=1", headers={"X-A": "1"}),
        )
        assert response.status_code == 200
        assert response.media_type == "text/plain"
        assert await body_of(response) == b"hello"
        assert resp1.read and resp1.closed
        assert resp2.closed is True
        first_call = client.calls[0][1]
        assert first_call["method"] == "POST"
        assert first_call["target"] == "/tokenize?x=1"
        assert first_call["content"] == b'{"q": 1}'
        assert first_call["headers"]["Authorization"] == "Bearer sk"
        assert first_call["headers"]["x-a"] == "1"

    asyncio.run(run())


def test_passthrough_first_error_paths():
    async def run():
        client = FakePassClient(
            [
                httpx.ConnectError("boom"),
                FakeStreamResponse(status_code=502, content=b"bad gateway", headers={"content-type": "text/plain"}),
            ]
        )
        topology = FakeTopology(
            backends={"a": FakeBackend("a", client=client), "b": FakeBackend("b", client=client)},
            passthrough_route=PassthroughRoute(backends=("a", "b")),
        )
        gateway = Gateway(topology, GatewayConfig())
        response = await passthrough_routes.handle_passthrough(
            gateway, make_request({}, path="/tokenize")
        )
        # 上游 5xx 会先回退；最后一次 5xx 原样透传。
        assert response.status_code == 502
        assert response.body == b"bad gateway"
        assert response.media_type == "text/plain"

        client2 = FakePassClient([httpx.ConnectError("one"), httpx.ConnectError("two")])
        topology2 = FakeTopology(
            backends={"a": FakeBackend("a", client=client2), "b": FakeBackend("b", client=client2)},
            passthrough_route=PassthroughRoute(backends=("a", "b")),
        )
        gateway2 = Gateway(topology2, GatewayConfig())
        response2 = await passthrough_routes.handle_passthrough(
            gateway2, make_request({}, path="/tokenize")
        )
        assert response2.status_code == 502
        assert json.loads(response2.body)["error"]["code"] == "backend_unavailable"

    asyncio.run(run())


def test_passthrough_all_fanout_success_and_failure():
    async def run():
        resp_a = FakeStreamResponse(status_code=200, content=b"ok", headers={"content-type": "text/plain"})
        resp_b = FakeStreamResponse(status_code=200, content=b"ok", headers={"content-type": "text/plain"})
        client = FakePassClient([resp_a, resp_b])
        topology = FakeTopology(
            backends={"prefill": FakeBackend("prefill", client=client), "decode": FakeBackend("decode", client=client)},
            passthrough_route=PassthroughRoute(backends=("prefill", "decode"), aggregate="all"),
        )
        gateway = Gateway(topology, GatewayConfig())
        response = await passthrough_routes.handle_passthrough(
            gateway, make_request({}, path="/start_profile")
        )
        assert response.status_code == 200
        assert response.body == b"ok"
        assert len(client.calls) == 2

        client2 = FakePassClient([resp_a, httpx.ConnectError("down")])
        topology2 = FakeTopology(
            backends={"prefill": FakeBackend("prefill", client=client2), "decode": FakeBackend("decode", client=client2)},
            passthrough_route=PassthroughRoute(backends=("prefill", "decode"), aggregate="all"),
        )
        gateway2 = Gateway(topology2, GatewayConfig())
        response2 = await passthrough_routes.handle_passthrough(
            gateway2, make_request({}, path="/start_profile")
        )
        assert response2.status_code == 502
        assert "decode" in json.loads(response2.body)["error"]["message"]

    asyncio.run(run())
