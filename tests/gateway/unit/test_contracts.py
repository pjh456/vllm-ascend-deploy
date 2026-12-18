"""Gateway 契约类型与透传白名单单元测试。"""
from __future__ import annotations

import pytest

from gateway.contracts import (
    PASSTHROUGH_PATHS,
    BackendUnavailable,
    PassthroughRoute,
    RequestContext,
    UpstreamHTTPError,
    auth_headers,
    next_req_id,
)


def _ctx(**overrides):
    values = dict(
        request_id="r1",
        api="/completions",
        stream=True,
        started_at=10.0,
        client_ip="127.0.0.1",
        request_bytes=5,
        original_payload={"prompt": "p"},
    )
    values.update(overrides)
    return RequestContext(**values)


def test_request_context_ttft_and_prefill_elapsed():
    ctx = _ctx()
    assert ctx.ttft is None
    ctx.first_chunk_at = 10.25
    assert ctx.ttft == 0.25
    ctx.prefill_done_at = 12.5
    assert ctx.prefill_elapsed == 2.5
    assert _ctx(stream=False, first_chunk_at=11.0).ttft is None


def test_error_types_carry_payload():
    err = UpstreamHTTPError(418, b"teapot", "text/plain")
    assert err.status_code == 418
    assert err.content == b"teapot"
    assert err.media_type == "text/plain"
    missing = BackendUnavailable("down", "custom_code")
    assert missing.message == "down"
    assert missing.code == "custom_code"


def test_auth_headers_only_adds_authorization_when_key_present():
    assert auth_headers("rid") == {"X-Request-Id": "rid"}
    assert auth_headers("rid", "sk-1") == {
        "X-Request-Id": "rid",
        "Authorization": "Bearer sk-1",
    }


def test_next_req_id_unique():
    assert next_req_id() != next_req_id()


def test_passthrough_paths_exact_prefix_and_methods():
    assert PASSTHROUGH_PATHS.allows("POST", "/tokenize")
    assert PASSTHROUGH_PATHS.allows("post", "/v1/embeddings")
    assert not PASSTHROUGH_PATHS.allows("GET", "/tokenize")
    assert not PASSTHROUGH_PATHS.allows("POST", "/v1/completions")
    assert PASSTHROUGH_PATHS.allows("GET", "/v1/models/foo")
    assert not PASSTHROUGH_PATHS.allows("POST", "/v1/models/foo")
    assert not PASSTHROUGH_PATHS.allows("GET", "/unknown")
    assert "/tokenize" in dict(PASSTHROUGH_PATHS.exact_routes())
    assert ("/v1/models/", ("GET",)) in PASSTHROUGH_PATHS.prefix_routes()


def test_passthrough_route_supported_flag():
    assert not PassthroughRoute().supported
    assert PassthroughRoute(backends=("single",)).supported
