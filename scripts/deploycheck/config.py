"""配置解析/路径换算纯函数（与原 scripts/check.py 行为一致）。"""
from __future__ import annotations

import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLACEHOLDER = re.compile(r"__[A-Z0-9_]+__")
JSON_FILES = ("kv-p.json", "kv-d.json", "p-additional.json", "d-additional.json", "mooncake.json")
PORT_KEYS = ("P_PORT", "D_PORT", "ROUTER_PORT", "METRICS_PORT")
PD_ONLY_KEYS = {
    "P_PORT", "D_PORT",
    "KV_CONNECTOR", "KV_BOOTSTRAP_PORT",
    "ROUTER_PREFILL_POLICY", "ROUTER_DECODE_POLICY",
}
# 兼容老配置：这些键允许缺省
OPTIONAL_KEYS = {
    "STACK_MODE",
    "SPEC_ENFORCE_EAGER",
    "SPEC_INDEX_SHARE",
    "ROUTER_IMPL",
    "HUGEPAGES_REQUIRED",
}
_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?\s*$", re.I)


def applicable(key: str, mode: str) -> bool:
    """该配置键在当前部署模式下是否有意义。"""
    if key in OPTIONAL_KEYS:
        return False
    if mode == "pd":
        return not key.startswith("S_")
    if key.startswith(("P_", "D_")):
        return False
    return key not in PD_ONLY_KEYS


def effective_env(real: dict[str, str], prefix: str, suffix: str) -> str:
    """与 engine/build_args.sh 的 effective() 保持一致。"""
    for key in (f"{prefix}_{suffix}", f"COMMON_{suffix}", suffix):
        if real.get(key):
            return real[key]
    return ""


def localize(value: str, root: str = ROOT) -> str:
    """把容器内 /opt/vllm/... 路径映射回仓库根目录。"""
    path = value[1:] if value.startswith("@") else value
    if path.startswith("/opt/vllm/"):
        path = os.path.join(root, path[len("/opt/vllm/"):])
    return path


def parse_size(text: str) -> int | None:
    """解析 docker 风格的大小（384g、512m、1073741824）。"""
    if not text:
        return None
    match = _SIZE_RE.match(str(text))
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    scale = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}[unit]
    return int(value * scale)


def parse_env(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, value = line.partition("=")
            if not sep:
                continue
            out[key.strip()] = value.strip().strip("'").strip('"')
    return out


def parse_env_text(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        out[key.strip()] = value.strip().strip("'").strip('"')
    return out


def kv_children_data(data: dict) -> dict[str, dict]:
    """返回 KV 配置里的 connector 字典（兼容 MultiConnector 与单 connector）。"""
    if not isinstance(data, dict):
        return {}
    name = data.get("kv_connector")
    # MultiConnector 的顶层 kv_connector 只是包装器，真正的子 connector 在
    # kv_connector_extra_config.connectors 里，必须展开后再做一致性校验。
    children = data.get("kv_connector_extra_config", {}).get("connectors")
    if isinstance(children, list):
        return {
            child.get("kv_connector"): child
            for child in children
            if isinstance(child, dict) and child.get("kv_connector")
        }
    if name:
        return {name: data}
    return {}


def kv_children(path: str, read_text=None) -> dict[str, dict]:
    """读取 JSON 配置并展开 connector；文件缺失/非法 JSON 返回空字典。"""
    if read_text is None:
        if not os.path.isfile(path):
            return {}
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError):
            return {}
        return kv_children_data(data)
    try:
        text = read_text(path)
    except OSError:
        return {}
    if not text:
        return {}
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    return kv_children_data(data)


def config_paths(key: str, value: str) -> list[str]:
    """@file 形式的参数值；additional-config 允许逗号分隔多个文件。"""
    if not value.startswith("@"):
        return []
    paths = value[1:].split(",") if key.endswith("ADDITIONAL_CONFIG") else [value[1:]]
    return [path.removeprefix("@") for path in paths if path]
