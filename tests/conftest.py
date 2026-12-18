"""Shared pytest configuration: make shim importable and keep host env isolated."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIM = REPO_ROOT / "shim"
for path in (str(REPO_ROOT), str(SHIM)):
    if path not in sys.path:
        sys.path.insert(0, path)


@pytest.fixture(autouse=True)
def _clean_deploy_env(monkeypatch):
    """Prevent host deployment variables from leaking into unit tests."""
    for key in list(os.environ):
        if key.startswith(("PD_", "LB_", "QWEN36_", "ROUTER_", "VLLM_")) or key in {
            "STACK_MODE",
            "BIND_IP",
            "OPENAI_API_KEY",
            "LOG_DEDUPE_RAW_DIR",
            "LOG_DEDUPE_TAG",
            "HOST_ID",
            "COMPOSE_PROJECT_NAME",
        }:
            monkeypatch.delenv(key, raising=False)
    yield
