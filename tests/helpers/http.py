"""ASGI request/response test helpers shared by gateway unit and integration tests."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from starlette.requests import Request


def make_request(
    payload: dict | None = None,
    path: str = "/v1/completions",
    headers: dict | None = None,
    *,
    method: str = "POST",
    query_string: bytes | str = b"",
    body_bytes: bytes | None = None,
    hold_open: bool = True,
) -> Request:
    if body_bytes is None:
        body_bytes = json.dumps(payload if payload is not None else {}).encode("utf-8")
    if isinstance(query_string, str):
        query_string = query_string.encode("utf-8")
    sent = False
    raw_headers = [(b"content-type", b"application/json")]
    for key, value in (headers or {}).items():
        raw_headers.append((key.lower().encode(), value.encode("utf-8")))

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        if hold_open:
            await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": raw_headers,
        "query_string": query_string,
        "http_version": "1.1",
        "scheme": "http",
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }
    return Request(scope, receive)


async def body_of(response) -> bytes:
    if hasattr(response, "body_iterator"):
        return b"".join([chunk async for chunk in response.body_iterator])
    return response.body


def get_request(query: dict | None = None, auth: str | None = None) -> SimpleNamespace:
    headers = {"authorization": auth} if auth else {}
    return SimpleNamespace(headers=headers, query_params=query or {})
