#!/usr/bin/env python3
"""主机配置自检：在起容器之前把能查的错全部查掉。

配置规则、宿主探测与副作用动作已拆分到 scripts/deploycheck/，本文件只做 CLI 编排，
兼容原有 `check.py <host>` 入口、输出与返回码。
"""
from __future__ import annotations

import os
import sys

try:  # 作为包导入（pytest: scripts.check）
    from .deploycheck.actions import ensure_engine_readable, ensure_vllm_user, make_world_readable
    from .deploycheck.compile_cache import probe_compile_cache
    from .deploycheck.config import (
        JSON_FILES,
        ROOT,
        applicable,
        config_paths,
        effective_env,
        json,
        kv_children,
        localize,
        parse_env,
        parse_size,
    )
    from .deploycheck.host import Host
    from .deploycheck.hugepages import evaluate_hugepages
    from .deploycheck.rules import (
        capture_summary,
        check_capture_keys,
        check_config_references,
        check_kv_p,
        check_mmc_local,
        check_pd_hisparse,
        check_ports,
        check_preempt_offload,
        check_required_env,
        check_required_json,
        check_router_kv_compat,
        check_runtime_env,
        check_single_host_yaml,
        check_single_kv,
        model_path_containment_errors,
        normalize_mode,
    )
except ImportError:  # 作为脚本直接运行（python3 scripts/check.py <host>）
    from deploycheck.actions import ensure_engine_readable, ensure_vllm_user, make_world_readable
    from deploycheck.compile_cache import probe_compile_cache
    from deploycheck.config import (
        JSON_FILES,
        ROOT,
        applicable,
        config_paths,
        effective_env,
        json,
        kv_children,
        localize,
        parse_env,
        parse_size,
    )
    from deploycheck.host import Host
    from deploycheck.hugepages import evaluate_hugepages
    from deploycheck.rules import (
        capture_summary,
        check_capture_keys,
        check_config_references,
        check_kv_p,
        check_mmc_local,
        check_pd_hisparse,
        check_ports,
        check_preempt_offload,
        check_required_env,
        check_required_json,
        check_router_kv_compat,
        check_runtime_env,
        check_single_host_yaml,
        check_single_kv,
        model_path_containment_errors,
        normalize_mode,
    )


def main(
    argv: list[str] | None = None,
    *,
    root: str = ROOT,
    host: Host | None = None,
    warn_fn=None,
    out_fn=print,
) -> int:
    argv = sys.argv if argv is None else argv
    host = host or Host(root)

    def warn(msg: str) -> None:
        if warn_fn is not None:
            warn_fn(msg)
        else:
            print(msg, file=sys.stderr)

    if len(argv) != 2:
        print("用法: check.py <host>", file=sys.stderr)
        return 2
    host_arg = argv[1]
    conf = os.path.join(root, "hosts", host_arg)
    env_file = os.path.join(conf, ".env")
    errors: list[str] = []

    if not host.isfile(env_file):
        print(f"缺少 {env_file}，先执行 make init HOST={host_arg}", file=sys.stderr)
        return 2

    tmpl = parse_env(os.path.join(root, "hosts", ".env.example"))
    real = parse_env(env_file)

    mode, mode_errors = normalize_mode(real)
    errors.extend(mode_errors)
    errors.extend(check_required_env(real, tmpl, mode))

    if not host.isfile(os.path.join(root, "env", "common.env")):
        errors.append("缺少 env/common.env")

    rt_tmpl_path = os.path.join(root, "hosts", "runtime.env.example")
    rt_path = os.path.join(conf, "runtime.env")
    rt_present = host.isfile(rt_path)
    rt = parse_env(rt_path) if rt_present else {}
    rt_tmpl_present = host.isfile(rt_tmpl_path)
    rt_tmpl = parse_env(rt_tmpl_path) if rt_tmpl_present else None
    errors.extend(
        check_runtime_env(
            rt,
            rt_tmpl,
            rt_present=rt_present,
            rt_tmpl_present=rt_tmpl_present,
        )
    )

    ensure_vllm_user(real, errors, host=host, root=root)
    ensure_engine_readable(conf, (real.get("ENGINE_GID") or "").strip(), errors, root=root)
    if not host.isfile("/etc/hccn.conf"):
        errors.append("宿主机缺少 /etc/hccn.conf（驱动网络配置），Mooncake HIXL 初始化会失败")
    probe_compile_cache(
        real,
        rt,
        errors,
        host=host,
        root=root,
        print_fn=out_fn,
        warn_fn=warn,
    )

    errors.extend(check_ports(real, mode))

    errors.extend(model_path_containment_errors(real))
    model_root = real.get("MODEL_ROOT", "")
    for key in ("MODEL", "DRAFT"):
        path = real.get(key, "")
        if not path:
            continue
        if not host.exists(path):
            errors.append(f"{key} 路径不存在: {path}")
        if model_root and not path.startswith(model_root.rstrip(os.sep) + os.sep):
            pass  # containment 已由 model_path_containment_errors 报告
        elif host.isdir(path):
            make_world_readable(key, path, model_root, errors, print_fn=out_fn)

    required_json = set(JSON_FILES) if mode == "pd" else set()
    errors.extend(
        check_config_references(
            real, mode, conf, root=root, fs=host, required_json=required_json
        )
    )
    errors.extend(check_capture_keys(real, mode))
    errors.extend(check_required_json(conf, required_json, host))

    tp = int(real.get("COMMON_TP") or 0)
    errors.extend(check_kv_p(real, mode, conf, tp, host))
    errors.extend(
        check_pd_hisparse(real, mode, conf, root=root, tp=tp, fs=host)
    )
    errors.extend(check_router_kv_compat(real, mode, conf, root=root, fs=host))
    errors.extend(check_mmc_local(real, mode, conf, tp, host))
    errors.extend(check_single_kv(real, mode, conf, root, tp, host))
    errors.extend(check_single_host_yaml(mode, conf, host))

    mmc_path = os.path.join(conf, "mmc-local.conf")
    mmc_text = host.read_text(mmc_path) if host.isfile(mmc_path) else None
    meminfo = None
    meminfo_error = None
    try:
        meminfo = host.meminfo()
    except (OSError, ValueError) as exc:
        meminfo_error = str(exc)
    hp = evaluate_hugepages(
        real,
        mode,
        mmc_text,
        meminfo=meminfo,
        meminfo_error=meminfo_error,
        mounts_text=host.mounts_text(),
        compose_text=host.compose_text(root),
        residual=host.residual_hugepages(),
        running_names=host.docker_running_names(),
        node_info=host.node_hugepages(),
        conf_name=os.path.basename(conf),
    )
    errors.extend(hp.errors)
    for line in hp.warnings:
        warn(line)
    for line in hp.summary:
        out_fn(line)

    if tp <= 0:
        errors.append("COMMON_TP 未设置")

    errors.extend(check_preempt_offload(real, mode, conf, tp, host))

    capture_lines, capture_warnings = capture_summary(real, mode)
    for line in capture_warnings:
        warn(f"WARN: {line}")

    out_fn(f"mode: {mode}")
    for line in capture_lines:
        out_fn(line)

    if errors:
        for item in errors:
            print(f"ERROR: {item}", file=sys.stderr)
        return 1
    out_fn(f"check ok: hosts/{host_arg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
