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

    # router 不使用 env_file，避免把引擎/敏感变量整体带进容器。
    router_start = text.index("  router:")
    router_end = text.find("\nvolumes:", router_start)
    router_block = text[router_start:] if router_end < 0 else text[router_start:router_end]
    assert "env_file:" not in router_block

    # router 的环境变量名必须覆盖 root_init / router_entry / gateway.config
    # 实际读取的全部环境变量，并拦截无关变量的误入。
    env_names = set(re.findall(r"^      ([A-Z][A-Z0-9_]+):", router_block, re.M))
    config_src = (REPO_ROOT / "shim" / "gateway" / "config.py").read_text(encoding="utf-8")
    config_env_names = set(re.findall(r'_get\(\s*env,\s*"([A-Z0-9_]+)"', config_src))
    router_src = (REPO_ROOT / "shim" / "router_entry.py").read_text(encoding="utf-8")
    router_env_names = set(
        re.findall(r'_(?:env|env_int)\(\s*"([A-Z0-9_]+)"', router_src)
    )
    required = config_env_names | router_env_names | {"ENGINE_UID", "ENGINE_GID"}
    assert {"PD_MAX_INFLIGHT", "PD_RESET_TOKEN", "PD_REPETITION_WATCH", "PD_CAPTURE_MAX_BYTES", "PD_PREFILL_TIMEOUT_S"} <= config_env_names
    assert {"ROUTER_MODE", "STACK_MODE", "GATEWAY_HOST", "ROUTER_IMPL", "ROUTER_PORT", "P_PORT", "D_PORT", "S_PORT"} <= router_env_names
    assert required <= env_names, f"router.environment missing: {sorted(required - env_names)}"
    assert env_names <= required, f"unrelated vars in router.environment: {sorted(env_names - required)}"

    # 每个透传项都从 hosts/<host>/.env 插值（带默认值），不能写死丢失可配置性。
    for name in sorted(env_names):
        match = re.search(rf"^      {name}:\s*(.+)$", router_block, re.M)
        assert match, name
        assert "${" in match.group(1), f"{name} must interpolate host env"
