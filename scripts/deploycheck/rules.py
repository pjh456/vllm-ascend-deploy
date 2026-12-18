"""纯配置规则校验：无文件修改、无网络、无子进程/宿主探测副作用。"""
from __future__ import annotations

import json
import os

from .config import (
    JSON_FILES,
    PLACEHOLDER,
    PORT_KEYS,
    applicable,
    config_paths,
    effective_env,
    kv_children,
    localize,
    parse_size,
)


def normalize_mode(real: dict[str, str]) -> tuple[str, list[str]]:
    errors: list[str] = []
    mode = (real.get("STACK_MODE") or "pd").strip().lower()
    if mode not in ("pd", "single"):
        errors.append(f"STACK_MODE 只能是 pd 或 single: {mode}")
        mode = "pd"
    return mode, errors


def check_required_env(real: dict[str, str], tmpl: dict[str, str], mode: str) -> list[str]:
    errors: list[str] = []
    missing = sorted(k for k in set(tmpl) - set(real) if applicable(k, mode))
    if missing:
        errors.append(f".env 缺少键: {', '.join(missing)}")
    unset = sorted(k for k, v in real.items() if "__" in v and applicable(k, mode))
    if unset:
        errors.append(f".env 仍有占位符: {', '.join(unset)}")
    return errors


def check_runtime_env(
    rt: dict[str, str],
    rt_tmpl: dict[str, str] | None,
    *,
    rt_present: bool,
    rt_tmpl_present: bool,
) -> list[str]:
    errors: list[str] = []
    if rt_tmpl_present:
        if not rt_present:
            errors.append("缺少 runtime.env")
        else:
            missing = sorted(set(rt_tmpl or {}) - set(rt))
            if missing:
                errors.append(f"runtime.env 缺少键: {', '.join(missing)}")
    return errors


def check_ports(real: dict[str, str], mode: str) -> list[str]:
    errors: list[str] = []
    port_keys = ("S_PORT", "ROUTER_PORT", "METRICS_PORT") if mode == "single" else PORT_KEYS
    ports = {k: real.get(k, "") for k in port_keys}
    if any(not v for v in ports.values()):
        missing_ports = [k for k, v in ports.items() if not v]
        errors.append(f"端口未设置: {', '.join(missing_ports)}")
    elif len(set(ports.values())) != len(ports):
        errors.append(f"端口重复: {ports}")
    return errors


def model_path_containment_errors(real: dict[str, str]) -> list[str]:
    errors: list[str] = []
    model_root = real.get("MODEL_ROOT", "")
    for key in ("MODEL", "DRAFT"):
        path = real.get(key, "")
        if not path or not model_root:
            continue
        if not path.startswith(model_root.rstrip(os.sep) + os.sep):
            errors.append(f"{key} 不在 MODEL_ROOT={model_root} 之下，容器内不可见")
    return errors


def check_config_references(
    real: dict[str, str],
    mode: str,
    conf_dir: str,
    *,
    root: str,
    fs,
    required_json: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    required_json = required_json or set()
    for key, value in real.items():
        if not applicable(key, mode):
            continue
        for raw in config_paths(key, value):
            path = localize("@" + raw, root)
            if not fs.isfile(path):
                errors.append(f"{key} 指向的文件不存在: @{raw}")
            elif path.endswith(".json") and os.path.basename(path) not in required_json:
                try:
                    json.loads(fs.read_text(path))
                except (json.JSONDecodeError, OSError) as exc:
                    errors.append(f"{key} 指向的 JSON 非法: @{raw}: {exc}")
    return errors


def check_capture_keys(real: dict[str, str], mode: str) -> list[str]:
    errors: list[str] = []
    capture_keys = ("S_CAPTURE_MODE",) if mode == "single" else ("P_CAPTURE_MODE", "D_CAPTURE_MODE")
    for key in capture_keys:
        if not real.get(key):
            errors.append(f"{key} 未设置")
    return errors


def check_required_json(conf_dir: str, required_json: set[str], fs) -> list[str]:
    errors: list[str] = []
    for name in required_json:
        path = os.path.join(conf_dir, name)
        if not fs.isfile(path):
            errors.append(f"缺少 {name}")
            continue
        text = fs.read_text(path)
        hit = PLACEHOLDER.findall(text)
        if hit:
            errors.append(f"{name} 仍有占位符: {', '.join(sorted(set(hit)))}")
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"{name} 不是合法 JSON: {exc}")
    return errors


def check_kv_p(real: dict[str, str], mode: str, conf_dir: str, tp: int, fs) -> list[str]:
    errors: list[str] = []
    kvp_path = os.path.join(conf_dir, "kv-p.json")
    if mode != "pd" or not fs.isfile(kvp_path):
        return errors
    try:
        kvp = json.loads(fs.read_text(kvp_path))
        mc = kvp["kv_connector_extra_config"]["connectors"][0]
        extra = mc["kv_connector_extra_config"]
        for role in ("prefill", "decode"):
            if int(extra[role]["tp_size"]) != tp:
                errors.append(f"kv-p.json {role}.tp_size 与 TP={tp} 不一致")
        bootstrap = str(real.get("KV_BOOTSTRAP_PORT", "")).strip()
        if bootstrap.lower() not in ("", "none") and str(mc["kv_port"]) != bootstrap:
            errors.append(
                f"kv-p.json kv_port={mc['kv_port']} 与 KV_BOOTSTRAP_PORT={bootstrap} 不一致"
            )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"kv-p.json 结构异常: {exc}")
    return errors


def check_router_kv_compat(
    real: dict[str, str], mode: str, conf_dir: str, *, root: str, fs
) -> list[str]:
    errors: list[str] = []
    router_impl = (real.get("ROUTER_IMPL") or "pd").strip().lower()
    if mode == "pd" and router_impl not in ("pd", "layerwise"):
        errors.append(f"ROUTER_IMPL 只能是 pd 或 layerwise: {router_impl}")
    if not (mode == "pd" and router_impl in ("pd", "layerwise")):
        return errors

    push: dict[str, bool] = {}
    store_layerwise: dict[str, bool] = {}
    for role, name in (("P", "kv-p.json"), ("D", "kv-d.json")):
        children = kv_children(os.path.join(conf_dir, name), fs.read_text)
        mooncake = children.get("MooncakeConnectorV2") or {}
        mc_extra = mooncake.get("kv_connector_extra_config") or {}
        push[role] = bool(mc_extra.get("use_layerwise"))
        store = children.get("AscendStoreConnector") or {}
        st_extra = store.get("kv_connector_extra_config") or {}
        store_layerwise[role] = bool(
            st_extra.get("use_layerwise")
            or st_extra.get("layerwise_num_shared_buffers")
        )

    if any(store_layerwise.values()) and router_impl != "layerwise":
        errors.append(
            "AscendStore layerwise 需要 D-first proxy：设置 ROUTER_IMPL=layerwise"
        )
    if any(store_layerwise.values()) and not all(push.values()):
        errors.append(
            "AscendStore layerwise 需要 kv-p.json/kv-d.json 的 MooncakeConnectorV2 "
            "use_layerwise=true（提供 slot-release fence）"
        )
    if router_impl == "layerwise":
        if not all(push.values()):
            errors.append(
                "ROUTER_IMPL=layerwise 需要 kv-p.json/kv-d.json 的 "
                "MooncakeConnectorV2 use_layerwise=true"
            )
        proxy = os.path.join(
            root, "shim", "load_balance_proxy_layerwise_server_example.py"
        )
        if not fs.isfile(proxy):
            errors.append(
                "ROUTER_IMPL=layerwise 缺少 "
                "shim/load_balance_proxy_layerwise_server_example.py"
            )
    elif any(push.values()):
        errors.append("Mooncake use_layerwise=true 需要 ROUTER_IMPL=layerwise")
    return errors


def check_mmc_local(
    real: dict[str, str], mode: str, conf_dir: str, tp: int, fs
) -> list[str]:
    errors: list[str] = []
    mmc_path = os.path.join(conf_dir, "mmc-local.conf")
    if mode == "pd" and fs.isfile(mmc_path):
        text = fs.read_text(mmc_path)
        import re

        match = re.search(r"world_size\s*=\s*(\d+)", text)
        if not match:
            errors.append("mmc-local.conf 缺少 world_size")
        elif int(match.group(1)) < tp * 2:
            errors.append(f"mmc-local.conf world_size 小于 TP*2={tp * 2}")
    return errors


def check_single_kv(
    real: dict[str, str], mode: str, conf_dir: str, root: str, tp: int, fs
) -> list[str]:
    errors: list[str] = []
    if mode != "single" or not real.get("S_KV_TRANSFER_CONFIG"):
        return errors
    for name in ("mmc-local.conf", "mmc-meta.conf"):
        if not fs.isfile(os.path.join(conf_dir, name)):
            errors.append(f"启用 KV 池时缺少 {name}")
    kv_path = localize(real["S_KV_TRANSFER_CONFIG"], root)
    if fs.isfile(kv_path):
        try:
            kv = json.loads(fs.read_text(kv_path))
            if (
                kv.get("kv_connector") != "AscendStoreConnector"
                or kv.get("kv_role") != "kv_both"
            ):
                errors.append("kv-single.json 应为 AscendStoreConnector + kv_role=kv_both")
        except json.JSONDecodeError:
            pass  # 语法错误已在上面的 @ 循环报告
    mmc_path = os.path.join(conf_dir, "mmc-local.conf")
    if fs.isfile(mmc_path):
        import re

        match = re.search(r"world_size\s*=\s*(\d+)", fs.read_text(mmc_path))
        if not match:
            errors.append("mmc-local.conf 缺少 world_size")
        elif int(match.group(1)) < tp:
            errors.append(f"mmc-local.conf world_size 小于 TP={tp}")
    return errors


def check_single_host_yaml(mode: str, conf_dir: str, fs) -> list[str]:
    errors: list[str] = []
    if mode != "single":
        return errors
    host_yaml = os.path.join(conf_dir, "host.yaml")
    if not fs.isfile(host_yaml):
        errors.append("缺少 host.yaml")
    else:
        import re

        if not re.search(r"^  single:", fs.read_text(host_yaml), re.M):
            errors.append("host.yaml 缺少 single 服务的 devices 映射")
    return errors


def check_preempt_offload(
    real: dict[str, str], mode: str, conf_dir: str, tp: int, fs
) -> list[str]:
    errors: list[str] = []
    if not (mode == "pd" and tp > 0):
        return errors
    shm_size = parse_size(real.get("MMC_SHM_SIZE") or "320g")
    for name in ("kv-p.json", "kv-d.json"):
        child = kv_children(os.path.join(conf_dir, name), fs.read_text).get(
            "PreemptOffloadConnector"
        ) or {}
        extra = child.get("kv_connector_extra_config") or {}
        per_rank = parse_size(extra.get("cpu_bytes_to_use_per_rank"))
        if not per_rank or not shm_size:
            continue
        need = int(per_rank * tp * 1.2)
        if need > shm_size:
            errors.append(
                f"{name} 的 PreemptOffload 需要约 {need / 1024**3:.0f}GiB shm"
                f"（{per_rank / 1024**3:.0f}GiB/rank × TP{tp} + 20% 余量），"
                f"超过 MMC_SHM_SIZE={real.get('MMC_SHM_SIZE') or '320g'}"
            )
    return errors


def capture_summary(real: dict[str, str], mode: str) -> tuple[list[str], list[str]]:
    """返回 (stdout 摘要行, stderr WARN 行)。"""
    def one(prefix: str) -> str:
        spec = int(effective_env(real, prefix, "SPEC_TOKENS") or 0)
        step = spec + 1
        seqs = int(effective_env(real, prefix, "MAX_NUM_SEQS") or 0)
        mode_name = (effective_env(real, prefix, "CAPTURE_MODE") or "").upper()
        prefill_cfg = (effective_env(real, prefix, "PREFILL_CAPTURE_TOKENS") or "").strip()
        prefill = (
            f"[{prefill_cfg}]（{len([x for x in prefill_cfg.split(',') if x.strip()])} 档）"
            if prefill_cfg
            else f"{step}..{step * seqs}（{seqs} 档）"
        )
        if mode_name == "FULL_DECODE_ONLY":
            return f"decode request 1..{seqs}（{seqs} 档）"
        if "FULL" in mode_name:
            return f"prefill token {prefill}；decode request 1..{seqs}（{seqs} 档）"
        if mode_name and mode_name != "NONE":
            return f"prefill token {prefill}"
        return "eager（不抓图）"

    warnings: list[str] = []
    for prefix in (("S",) if mode == "single" else ("P", "D")):
        m = (effective_env(real, prefix, "CAPTURE_MODE") or "").upper()
        if m and m not in ("NONE", "FULL_DECODE_ONLY") and "FULL" not in m:
            if not (effective_env(real, prefix, "PREFILL_CAPTURE_TOKENS") or "").strip():
                seqs = int(effective_env(real, prefix, "MAX_NUM_SEQS") or 0)
                warnings.append(
                    f"{prefix}_CAPTURE_MODE={m} 未设置 {prefix}_PREFILL_CAPTURE_TOKENS，"
                    f"仍会按 (spec+1)*i 抓 4..{4 * seqs} 的小网格，真实 prefill chunk 命中不到"
                )
    if mode == "single":
        summary = [f"capture grid: {one('S')}"]
    else:
        summary = [f"capture grid: P={one('P')}；D={one('D')}"]
    return summary, warnings
