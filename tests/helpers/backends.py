"""Fake HTTP clients and responses for topology tests (no real network)."""
from __future__ import annotations

import json


class DummyClient:
    async def aclose(self) -> None:
        return None


class FakePrefillResponse:
    def __init__(self, data: dict) -> None:
        self._data = data

    def json(self) -> dict:
        return self._data

    @property
    def content(self) -> bytes:
        return json.dumps(self._data).encode("utf-8")

    def raise_for_status(self) -> None:
        return None


class Resp:
    def raise_for_status(self) -> None:
        return None


class RecordingPostClient:
    """Minimal httpx-like client recording /reset_prefix_cache posts."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def post(self, path, params=None, timeout=None):
        self.calls.append((path, dict(params or {})))
        return Resp()

    async def aclose(self) -> None:
        return None


class FakeStreamResponse:
    def __init__(
        self,
        status_code=200,
        chunks=None,
        headers=None,
        content=b"",
    ):
        self.status_code = status_code
        if chunks is None:
            chunks = (content,) if content else (b"",)
        self.chunks = list(chunks)
        self.headers = headers or {"content-type": "application/json"}
        self.content = content
        self.closed = False
        self.read = False

    async def aiter_bytes(self):
        for chunk in self.chunks:
            yield chunk

    async def aread(self):
        self.read = True
        return self.content

    async def aclose(self):
        self.closed = True


class FakePassClient:
    """带 build_request/send/request 的最小 httpx-like 客户端。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.closed = False

    def build_request(self, method, target, content=None, headers=None):
        return {"method": method, "target": target, "content": content, "headers": headers}

    async def send(self, req, stream=True):
        self.calls.append(("send", req))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def request(self, method, target, content=None, headers=None):
        self.calls.append(("request", method, target, content, headers))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def get(self, path, timeout=None, headers=None):
        self.calls.append(("get", path, timeout, headers))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def aclose(self):
        self.closed = True
