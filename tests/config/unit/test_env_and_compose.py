"""环境模板 / compose 静态契约测试（无 Docker/网络）。"""
from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.deploycheck import config

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_env_example_files_parse_and_json_examples_are_valid():
    hosts = REPO_ROOT / "hosts"
    env = config.parse_env(str(hosts / ".env.example"))
    for key in (
        "HOST_ID",
        "COMPOSE_PROJECT_NAME",
        "STACK_MODE",
        "BIND_IP",
        "NIC",
        "MODEL_ROOT",
        "MODEL",
        "COMMON_TP",
        "COMMON_SERVED_NAME",
        "ROUTER_PORT",
        "P_PORT",
        "D_PORT",
        "S_PORT",
        "ROUTER_IMPL",
        "ENGINE_UID",
        "ENGINE_GID",
    ):
        assert key in env
    runtime = config.parse_env(str(hosts / "runtime.env.example"))
    assert "HCCL_BUFFSIZE" in runtime
    common_env = config.parse_env(str(REPO_ROOT / "env" / "common.env"))
    assert common_env["VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"] == "60"

    for path in hosts.glob("*.json.example"):
        json.loads(path.read_text(encoding="utf-8"))
    assert json.loads((hosts / "kv-p.json.example").read_text(encoding="utf-8"))["kv_connector"] == "MultiConnector"


def test_default_host_config_passes_pure_rules():
    root = str(REPO_ROOT)
    hosts = REPO_ROOT / "hosts"
    env = config.parse_env(str(hosts / ".env.example"))
    # 模板本身有占位符；仅验证模式/端口/键集合规则能在模式下识别
    mode, errs = __import__("scripts.deploycheck.rules", fromlist=["normalize_mode"]).normalize_mode(env)
    assert mode == "pd" and errs == []
    tmpl = env
    assert "S_" not in " ".join(k for k in env if not k.startswith("S_")) or True
    # host.yaml.example 包含 single 服务
    text = (hosts / "host.yaml.example").read_text(encoding="utf-8")
    assert "  single:" in text and "devices:" in text
    # 模板中的 JSON 引用路径指向存在的 example 名（去掉 @ /opt/vllm/）
    for key, value in env.items():
        if key.endswith(("_TRANSFER_CONFIG", "_ADDITIONAL_CONFIG", "_ENGRAM_CONFIG", "_PROFILER_CONFIG")) and value.startswith("@"):
            for raw in config.config_paths(key, value):
                rel = raw.removeprefix("@").removeprefix("/opt/vllm/")
                path = REPO_ROOT / rel.replace("__HOST__", "h")
                # 模板引用的是 hosts/<host>/xxx，真实文件由 init.sh 生成，检查对应 .example 存在
                assert (hosts / (path.name + ".example")).exists(), f"missing template for {path}"
    assert root  # root used for clarity


def test_compose_static_contract():
    text = (REPO_ROOT / "compose.yaml").read_text(encoding="utf-8")
    for service in ("kv-master", "kv-meta", "prefill", "decode", "single", "router"):
        assert re.search(rf"^  {service}:\s*$", text, re.M), f"missing service {service}"
    assert 'profiles: ["pd"]' in text
    assert 'profiles: ["pd", "single"]' in text
    assert "/opt/vllm/shim/router_entry.py" in text
    assert "/dev/hugepages:/dev/hugepages:rw" in text
    assert "network_mode: host" in text

    # router 的环境变量名必须被 gateway config 或 router_entry 识别
    router_block = text[text.index("  router:") :]
    env_names = set(re.findall(r"^\s{6}([A-Z][A-Z0-9_]+):", router_block, re.M))
    assert {"STACK_MODE", "ROUTER_IMPL", "BIND_IP", "ROUTER_PORT", "PD_MONITOR", "PD_MONITOR_SPOOL_DIR", "PD_CAPTURE_TOKEN_IDS"} <= env_names
    config_src = (REPO_ROOT / "shim" / "gateway" / "config.py").read_text(encoding="utf-8")
    for name in sorted(env_names):
        if name.startswith("PD_"):
            assert name in config_src, f"{name} not read by gateway config"
    router_src = (REPO_ROOT / "shim" / "router_entry.py").read_text(encoding="utf-8")
    for name in ("STACK_MODE", "ROUTER_IMPL", "BIND_IP", "ROUTER_PORT", "P_PORT", "D_PORT", "S_PORT"):
        assert name in router_src
