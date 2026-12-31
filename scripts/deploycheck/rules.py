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

_MEMFABRIC_TRANSFER_PROTOCOLS = ("sdma", "device_rdma", "device_urma")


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


def _read_json_config_value(real: dict[str, str], key: str, root: str, fs):
    """读取环境变量里的内联 JSON 或 @file JSON，返回 (data, error)。"""
    raw = (real.get(key) or "").strip()
    if not raw:
        return None, None
    if raw.startswith("@"):
        path = localize(raw, root)
        if not fs.isfile(path):
            return None, f"{key} 指向的文件不存在: {raw}"
        try:
            return json.loads(fs.read_text(path)), None
        except (json.JSONDecodeError, OSError) as exc:
            return None, f"{key} 指向的 JSON 非法: {raw}: {exc}"
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, f"{key} 不是合法 JSON: {exc}"


def _raw_kv_children(data) -> list[dict]:
    """保留原始 connector 顺序；仅返回 dict 子项。"""
    if not isinstance(data, dict):
        return []
    extra = data.get("kv_connector_extra_config") or {}
    connectors = extra.get("connectors") if isinstance(extra, dict) else None
    if isinstance(connectors, list):
        return [child for child in connectors if isinstance(child, dict)]
    if data.get("kv_connector"):
        return [data]
    return []


def _validate_kv_extra_keys(name: str, data, errors: list[str]) -> None:
    if not isinstance(data, dict):
        return
    extra = data.get("kv_connector_extra_config") or {}
    if isinstance(extra, dict) and "memfabric_host_staging" in extra:
        errors.append(f"{name} 含无效键 memfabric_host_staging（当前代码未实现，删除该项）")
    for child in _raw_kv_children(data):
        connector = child.get("kv_connector")
        child_extra = child.get("kv_connector_extra_config") or {}
        if not isinstance(child_extra, dict):
            continue
        if "memfabric_host_staging" in child_extra:
            errors.append(
                f"{name} {connector} 含无效键 memfabric_host_staging（当前代码未实现，删除该项）"
            )
        if connector == "MooncakeConnectorV2":
            protocol = child_extra.get("memfabric_transfer_protocol")
            if protocol is not None and str(protocol) not in _MEMFABRIC_TRANSFER_PROTOCOLS:
                errors.append(
                    f"{name} MooncakeConnectorV2 memfabric_transfer_protocol="
                    f"{protocol!r} 非法，应为 {'/'.join(_MEMFABRIC_TRANSFER_PROTOCOLS)}"
                )


def _hisparse_host_pool_min_gib(real: dict[str, str], tp: int, fs) -> tuple[float | None, str]:
    """按 Qwen4 QSA C8 + 可选 BF16 MTP draft 规划公式估算 host_pool_gib 启动下限。

    与 vllm-ascend 当前 `create_hisparse_layout` 的计费一致：
    blocks = ceil(max_model_len/block_size) + 2；每块按 logical_block_bytes 计费。
    无法读取模型配置或不是 Qwen4 时返回 None（不做估算）。
    """
    model = (real.get("MODEL") or "").strip()
    if not model or tp <= 0:
        return None, ""
    cfg_path = os.path.join(model, "config.json")
    if not fs.isfile(cfg_path):
        return None, ""
    try:
        cfg = json.loads(fs.read_text(cfg_path))
    except (json.JSONDecodeError, OSError):
        return None, ""
    if not isinstance(cfg, dict):
        return None, ""
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_type = cfg.get("model_type") or text.get("model_type")
    if model_type not in ("qwen4_exp", "qwen4_exp_text"):
        return None, ""
    layer_types = text.get("layer_types") or []
    sparse_layers = sum(1 for item in layer_types if item == "full_attention")
    if sparse_layers <= 0:
        layers = int(text.get("num_hidden_layers") or 0)
        interval = int(text.get("full_attention_interval") or 0)
        if layers > 0 and interval > 0 and layers % interval == 0:
            sparse_layers = layers // interval
    head_dim = int(text.get("head_dim") or 0)
    total_heads = int(text.get("num_key_value_heads") or 0)
    if sparse_layers <= 0 or head_dim <= 0 or total_heads <= 0:
        return None, ""
    local_heads = max(1, total_heads // tp)
    # QSAInt8C8Spec: num_heads/head slots=2, state_content=local*(head_dim+4)；
    # planner 再乘 total_num_kv_heads。
    target_bytes_per_token = total_heads * local_heads * (head_dim + 4)
    try:
        spec_tokens = int(effective_env(real, "D", "SPEC_TOKENS") or 0)
    except ValueError:
        spec_tokens = 0
    draft_layers = 0
    if spec_tokens > 0:
        mtp = text.get("mtp") if isinstance(text.get("mtp"), dict) else {}
        mtp_types = mtp.get("layer_types") or []
        if mtp_types:
            draft_layers = sum(1 for item in mtp_types if item == "full_attention")
        else:
            draft_layers = int(text.get("mtp_num_hidden_layers") or 0)
    # AttentionSpec BF16 draft: state_content=(head_size+head_size_v)*2，再乘 total heads。
    draft_bytes_per_token = total_heads * (2 * head_dim * 2) if draft_layers else 0
    try:
        block_size = int(effective_env(real, "D", "BLOCK_SIZE") or 0)
        max_model_len = int(effective_env(real, "D", "MAX_MODEL_LEN") or 0)
    except ValueError:
        return None, ""
    if block_size <= 0 or max_model_len <= 0:
        return None, ""
    blocks = (max_model_len + block_size - 1) // block_size + 2
    per_block = block_size * (
        sparse_layers * target_bytes_per_token + draft_layers * draft_bytes_per_token
    )
    min_gib = blocks * per_block / (1024**3)
    detail = (
        f"model={model_type}, sparse_layers={sparse_layers}, draft_layers={draft_layers}, "
        f"max_model_len={max_model_len}, block_size={block_size}"
    )
    return min_gib, detail


def check_pd_hisparse(
    real: dict[str, str],
    mode: str,
    conf_dir: str,
    *,
    root: str,
    tp: int,
    fs,
) -> list[str]:
    """校验 PD 模式下 Qwen4 C8 风格的 D 侧 HiSparse + Mooncake MemFabric Pull 配置。"""
    errors: list[str] = []
    if mode != "pd":
        return errors
    kvp_path = os.path.join(conf_dir, "kv-p.json")
    kvd_path = os.path.join(conf_dir, "kv-d.json")
    kvp = None
    kvd = None
    for name, path in (("kv-p.json", kvp_path), ("kv-d.json", kvd_path)):
        if not fs.isfile(path):
            continue
        try:
            data = json.loads(fs.read_text(path))
        except json.JSONDecodeError:
            data = None
        if data is not None:
            _validate_kv_extra_keys(name, data, errors)
        if name == "kv-p.json":
            kvp = data
        else:
            kvd = data
    if not isinstance(kvd, dict):
        return errors
    children = _raw_kv_children(kvd)
    names = [child.get("kv_connector") for child in children]
    if "HiSparseConnector" not in names:
        return errors

    if kvd.get("kv_connector") != "MultiConnector":
        errors.append("kv-d.json 启用 HiSparse 时顶层应为 MultiConnector")
    if kvd.get("kv_role") != "kv_consumer":
        errors.append("kv-d.json 启用 HiSparse 时顶层 kv_role 应为 kv_consumer")
    if "MooncakeConnectorV2" not in names:
        errors.append("kv-d.json 启用 HiSparse 时缺少 MooncakeConnectorV2 子连接器")
    elif names.index("HiSparseConnector") > names.index("MooncakeConnectorV2"):
        errors.append("kv-d.json 中 HiSparseConnector 必须排在 MooncakeConnectorV2 之前")

    his = children[names.index("HiSparseConnector")]
    if his.get("kv_role") != "kv_consumer":
        errors.append("kv-d.json HiSparseConnector 的 kv_role 应为 kv_consumer")
    his_extra = his.get("kv_connector_extra_config") or {}
    host_pool_gib = None
    if not isinstance(his_extra, dict) or "host_pool_gib" not in his_extra:
        errors.append("kv-d.json HiSparseConnector 缺少 host_pool_gib")
    else:
        try:
            host_pool_gib = float(his_extra["host_pool_gib"])
            if host_pool_gib <= 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append("kv-d.json HiSparseConnector.host_pool_gib 必须为正数")
            host_pool_gib = None

    if "MooncakeConnectorV2" in names:
        moon = children[names.index("MooncakeConnectorV2")]
        if moon.get("kv_role") != "kv_consumer":
            errors.append("kv-d.json MooncakeConnectorV2 的 kv_role 应为 kv_consumer")
        moon_extra = moon.get("kv_connector_extra_config") or {}
        if not isinstance(moon_extra, dict):
            moon_extra = {}
        if moon_extra.get("transfer_backend") != "memfabric":
            errors.append("kv-d.json HiSparse PD 需要 MooncakeConnectorV2 transfer_backend=memfabric")
        if moon_extra.get("use_layerwise", False) is not False:
            errors.append(
                "kv-d.json HiSparse QSA C8 PD 需要 MooncakeConnectorV2 use_layerwise=false"
            )
        for side in ("prefill", "decode"):
            topo = moon_extra.get(side) or {}
            if isinstance(topo, dict) and "tp_size" in topo:
                try:
                    if int(topo["tp_size"]) != tp:
                        errors.append(
                            f"kv-d.json {side}.tp_size 与 TP={tp} 不一致"
                        )
                except (TypeError, ValueError):
                    errors.append(f"kv-d.json {side}.tp_size 非法")

    if isinstance(kvp, dict):
        p_children = _raw_kv_children(kvp)
        p_names = [child.get("kv_connector") for child in p_children]
        if "HiSparseConnector" in p_names:
            errors.append("kv-p.json（producer）不应包含 HiSparseConnector；HiSparse 只能启用 Decode")
        if kvp.get("kv_connector") != "MultiConnector":
            errors.append("kv-p.json 在 HiSparse PD 下应为 MultiConnector")
        if kvp.get("kv_role") != "kv_producer":
            errors.append("kv-p.json 在 HiSparse PD 下 kv_role 应为 kv_producer")
        if "MooncakeConnectorV2" in p_names:
            p_moon = p_children[p_names.index("MooncakeConnectorV2")]
            if p_moon.get("kv_role") != "kv_producer":
                errors.append("kv-p.json MooncakeConnectorV2 的 kv_role 应为 kv_producer")
            p_extra = p_moon.get("kv_connector_extra_config") or {}
            if not isinstance(p_extra, dict):
                p_extra = {}
            if p_extra.get("transfer_backend") != "memfabric":
                errors.append("kv-p.json HiSparse PD 需要 MooncakeConnectorV2 transfer_backend=memfabric")
        else:
            errors.append("kv-p.json 在 HiSparse PD 下缺少 MooncakeConnectorV2")

    d_att, err = _read_json_config_value(real, "D_ATTENTION_CONFIG", root, fs)
    if err:
        errors.append(err)
    elif d_att is None:
        errors.append("kv-d.json 启用 HiSparse 时必须设置 D_ATTENTION_CONFIG")
    elif not isinstance(d_att, dict) or not isinstance(d_att.get("hisparse_config"), dict):
        errors.append("D_ATTENTION_CONFIG 必须包含 hisparse_config 对象")
    elif d_att["hisparse_config"].get("eager_host_mirror", True) is False:
        errors.append("D_ATTENTION_CONFIG 的 hisparse_config.eager_host_mirror 应保持 true")
    p_att, p_err = _read_json_config_value(real, "P_ATTENTION_CONFIG", root, fs)
    if p_err:
        errors.append(p_err)
    elif isinstance(p_att, dict) and p_att.get("hisparse_config") is not None:
        errors.append("P_ATTENTION_CONFIG（kv_producer）不应启用 hisparse_config")

    if host_pool_gib is not None:
        min_gib, detail = _hisparse_host_pool_min_gib(real, tp, fs)
        if min_gib is not None and host_pool_gib + 1e-6 < min_gib:
            errors.append(
                f"kv-d.json host_pool_gib={host_pool_gib:g} 低于启动下限 "
                f"{min_gib:.2f}GiB/rank（{detail}）"
            )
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
            connectors = (kv.get("kv_connector_extra_config") or {}).get("connectors")
            is_single_store = (
                kv.get("kv_connector") == "AscendStoreConnector"
                and kv.get("kv_role") == "kv_both"
            )
            is_multi_with_store = (
                kv.get("kv_connector") == "MultiConnector"
                and kv.get("kv_role") == "kv_both"
                and isinstance(connectors, list)
                and any(
                    isinstance(child, dict)
                    and child.get("kv_connector") == "AscendStoreConnector"
                    and child.get("kv_role") == "kv_both"
                    for child in connectors
                )
            )
            if not (is_single_store or is_multi_with_store):
                errors.append(
                    "kv-single.json 应为 AscendStoreConnector（或含 AscendStoreConnector 的 "
                    "MultiConnector）+ kv_role=kv_both"
                )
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
