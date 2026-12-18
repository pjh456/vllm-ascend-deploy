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
