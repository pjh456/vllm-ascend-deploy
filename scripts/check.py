#!/usr/bin/env python3
"""主机配置自检：在起容器之前把能查的错全部查掉。"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
    "STACK_MODE", "SPEC_ENFORCE_EAGER", "ROUTER_IMPL", "HUGEPAGES_REQUIRED",
}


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


def localize(value: str) -> str:
    """把容器内 /opt/vllm/... 路径映射回仓库根目录。"""
    path = value[1:] if value.startswith("@") else value
    if path.startswith("/opt/vllm/"):
        path = os.path.join(ROOT, path[len("/opt/vllm/"):])
    return path


_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?\s*$", re.I)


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


def kv_children(path: str) -> dict[str, dict]:
    """返回 KV 配置里的 connector 字典（兼容 MultiConnector 与单 connector）。"""
    if not os.path.isfile(path):
        return {}
    try:
        data = json.load(open(path, encoding="utf-8"))
    except json.JSONDecodeError:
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


def config_paths(key: str, value: str) -> list[str]:
    """@file 形式的参数值；additional-config 允许逗号分隔多个文件。"""
    if not value.startswith("@"):
        return []
    paths = value[1:].split(",") if key.endswith("ADDITIONAL_CONFIG") else [value[1:]]
    return [path.removeprefix("@") for path in paths if path]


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


def resolve_remote_sha(repo: str, ref: str, proxy: str) -> str | None:
    """ls-remote 解析分支 HEAD；失败返回 None（调用方决定跳过还是报错）。"""
    if not repo or not ref:
        return None
    env = dict(os.environ)
    if proxy:
        env["https_proxy"] = env["http_proxy"] = proxy
    try:
        proc = subprocess.run(
            ["git", "ls-remote", repo, ref],
            capture_output=True, text=True, timeout=60, env=env,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    parts = proc.stdout.split()
    return parts[0] if parts else None


def make_world_readable(key: str, path: str, model_root: str, errors: list[str]) -> None:
    """引擎以非 root 账号运行；模型文件/目录若是 0600/0700，加载时会 FileNotFoundError。
    检查 MODEL_ROOT、中间父目录、模型目录自身及整棵树，就地补 other 读/遍历位，
    并拒绝符号链接逃逸出 MODEL_ROOT。"""
    import stat

    root = os.path.abspath(model_root or path)
    real_root = os.path.realpath(root)
    real_path = os.path.realpath(path)
    prefix = real_root.rstrip(os.sep) + os.sep
    if not (real_path == real_root or real_path.startswith(prefix)):
        errors.append(
            f"{key} 实际路径不在 MODEL_ROOT={model_root} 之下（符号链接逃逸）: "
            f"{path} -> {real_path}"
        )
        return

    # MODEL_ROOT 以上的祖先目录只检查 other x（不修改模型根外路径）。
    cur = os.path.dirname(root)
    while cur and cur != os.path.dirname(cur):
        try:
            st = os.stat(cur)
        except OSError:
            break
        if stat.S_ISDIR(st.st_mode) and not (stat.S_IMODE(st.st_mode) & 0o001):
            errors.append(
                f"{key} 路径祖先 {cur} 缺少 other x (mode {oct(stat.S_IMODE(st.st_mode))})，"
                "引擎账号无法遍历"
            )
        cur = os.path.dirname(cur)

    fixed: list[str] = []

    def fix_path(p: str) -> None:
        try:
            lst = os.lstat(p)
        except OSError as exc:
            errors.append(f"无法 stat {key} 路径 {p}: {exc}")
            return
        if stat.S_ISLNK(lst.st_mode):
            target = os.path.realpath(p)
            if not (target == real_root or target.startswith(prefix)):
                errors.append(
                    f"{key} 包含指向 MODEL_ROOT 之外的符号链接: {p} -> {target}"
                )
                return
            # 链接目标仍在 MODEL_ROOT 内：继续检查/补目标权限（不递归目录链接）。
        try:
            st = os.stat(p)
        except OSError as exc:
            errors.append(f"无法 stat {key} 路径 {p}: {exc}")
            return
        mode = stat.S_IMODE(st.st_mode)
        need_read = not (mode & 0o004)
        need_traverse = stat.S_ISDIR(st.st_mode) and not (mode & 0o001)
        if not (need_read or need_traverse):
            return
        want = mode | 0o444
        if stat.S_ISDIR(st.st_mode) or (mode & 0o111):
            want |= 0o111
        try:
            os.chmod(p, want)
            fixed.append(p)
        except OSError as exc:
            errors.append(f"chmod {p} 失败: {exc}")

    rel = os.path.relpath(os.path.abspath(path), root)
    fix_path(root)
    cur = root
    if rel != ".":
        for part in rel.split(os.sep):
            cur = os.path.join(cur, part)
            fix_path(cur)
    if os.path.isdir(path):
        for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
            fix_path(dirpath)
            for name in dirnames + filenames:
                fix_path(os.path.join(dirpath, name))
    if fixed:
        print(f"补权限 {key}: {len(fixed)} 项（如 {fixed[0]}）")


def ensure_vllm_user(real: dict[str, str], errors: list[str]) -> None:
    """校验 ENGINE_UID/GID 并在宿主机缺 vllm 账号时就地创建。

    make up 在终端里跑，sudo 会直接要密码；建不出来/冲突才记错误。
    """
    uid = (real.get("ENGINE_UID") or "").strip()
    gid = (real.get("ENGINE_GID") or "").strip()
    if not uid:
        return  # 缺键由 .env 缺键检查报告
    if not uid.isdigit() or int(uid) == 0:
        errors.append(f"ENGINE_UID 必须是非零数字: {uid!r}")
        return
    if not gid.isdigit() or int(gid) == 0:
        errors.append(f"ENGINE_GID 必须是非零数字（宿主机 HwHiAiUser 组 gid）: {gid!r}")
    else:
        grp = subprocess.run(
            ["getent", "group", gid], capture_output=True, text=True
        ).stdout.strip()
        if not grp:
            errors.append(f"ENGINE_GID={gid} 在宿主机不存在（应为 HwHiAiUser 组 gid）")
        elif grp.split(":", 1)[0] != "HwHiAiUser":
            errors.append(
                f"ENGINE_GID={gid} 对应宿主机组 {grp.split(':', 1)[0]}，必须指向 HwHiAiUser 组"
            )
        try:
            # root 启动的 systemd 服务天然可以清理缓存；只约束普通部署用户。
            if os.geteuid() != 0:
                user_groups = set(os.getgroups()) | {os.getegid()}
                if int(gid) not in user_groups:
                    errors.append(
                        f"当前部署用户不在 HwHiAiUser(gid={gid}) 组，无法直接清理缓存；"
                        "执行 sudo usermod -aG HwHiAiUser \"$USER\" 后重新登录"
                    )
        except OSError:
            pass

    entry = subprocess.run(
        ["getent", "passwd", "vllm"], capture_output=True, text=True
    ).stdout.strip()
    if entry:
        fields = entry.split(":")
        cur_uid = fields[2] if len(fields) > 2 else "?"
        if cur_uid == uid:
            return
        errors.append(f"宿主机账号 vllm 的 uid={cur_uid} 与 ENGINE_UID={uid} 不一致")
        return
    occupant = subprocess.run(
        ["getent", "passwd", uid], capture_output=True, text=True
    ).stdout.strip()
    if occupant:
        errors.append(
            f"ENGINE_UID={uid} 已被账号 {occupant.split(':', 1)[0]} 占用；"
            "专用 vllm 账号需要空闲 uid"
        )
        return
    script = os.path.join(ROOT, "scripts", "setup-vllm-user.sh")
    if subprocess.run(["bash", script, uid]).returncode != 0:
        errors.append(f"ENGINE_UID={uid} 无对应账号且自动创建失败：手动跑 scripts/setup-vllm-user.sh {uid}")
        return
    entry = subprocess.run(
        ["getent", "passwd", "vllm"], capture_output=True, text=True
    ).stdout.strip()
    if not entry or entry.split(":")[2] != uid:
        errors.append(f"自动创建 vllm 账号后校验失败（期望 uid={uid}）")


def ensure_engine_readable(conf_dir: str, gid_text: str, errors: list[str]) -> None:
    """确保引擎账号（主 gid=ENGINE_GID）能读 hosts 配置及 engine/shim/env 脚本。"""
    import stat

    if not gid_text.isdigit():
        return
    gid = int(gid_text)
    bases = [
        conf_dir,
        os.path.join(ROOT, "env"),
        os.path.join(ROOT, "engine"),
        os.path.join(ROOT, "shim"),
    ]

    def check_one(p: str) -> None:
        try:
            lst = os.lstat(p)
            st = os.stat(p)
        except OSError:
            return
        if stat.S_ISLNK(lst.st_mode):
            return
        mode = stat.S_IMODE(st.st_mode)
        is_dir = stat.S_ISDIR(st.st_mode)
        other_ok = bool(mode & 0o004) and (not is_dir or bool(mode & 0o001))
        group_ok = (
            st.st_gid == gid
            and bool(mode & 0o040)
            and (not is_dir or bool(mode & 0o010))
        )
        if other_ok or group_ok:
            return
        try:
            if st.st_gid != gid:
                os.chown(p, -1, gid)
            mode2 = stat.S_IMODE(os.stat(p).st_mode)
            want = mode2 | 0o040
            if is_dir or (mode2 & 0o111):
                want |= 0o010
            os.chmod(p, want)
        except OSError as exc:
            errors.append(
                f"引擎账号(gid={gid}) 无法读取 {p} (mode={oct(mode)}, gid={st.st_gid})，"
                f"自动补权限失败: {exc}"
            )

    # 仓库根与 hosts 目录本身需要可进入。
    for p in (ROOT, os.path.join(ROOT, "hosts")):
        check_one(p)
    for base in bases:
        if not os.path.exists(base):
            continue
        check_one(base)
        if os.path.isdir(base):
            for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
                if dirpath != base:
                    check_one(dirpath)
                for name in dirnames + filenames:
                    check_one(os.path.join(dirpath, name))


COMPILE_CACHE_DIRS = ("triton", "vllm", "static-kernel", "torch_extensions")
HUGEPAGE_HEADROOM_BYTES = 8 * 1024**3


def docker_running_names() -> list[str] | None:
    try:
        proc = subprocess.run(
            ["docker", "ps", "--format", "{{.Names}}"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return [name.strip() for name in proc.stdout.splitlines() if name.strip()]


def check_hugepages(real: dict[str, str], mode: str, conf: str, errors: list[str]) -> None:
    """校验 MemCache host_shm 的 /dev/hugepages 2M 大页配置与残留。

    HUGEPAGES_REQUIRED=true 时硬校验；缺省/false 时只打印 WARN，兼容尚未
    迁移大页的主机（如 1.8 过渡期，MemFabric 在 HugePages_Free=0 时回退
    /dev/shm）。
    """
    raw_flag = (real.get("HUGEPAGES_REQUIRED") or "false").strip().lower()
    if raw_flag in ("1", "true", "yes", "on"):
        required = True
    elif raw_flag in ("0", "false", "no", "off", ""):
        required = False
    else:
        errors.append(f"HUGEPAGES_REQUIRED 只能是 true/false: {raw_flag!r}")
        required = False

    mmc_path = os.path.join(conf, "mmc-local.conf")
    world_size: int | None = None
    dram_size: int | None = None
    if os.path.isfile(mmc_path):
        for raw in open(mmc_path, encoding="utf-8"):
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = (part.strip() for part in line.split("=", 1))
            if key.endswith("local_service.world_size") and value.isdigit():
                world_size = int(value)
            elif key.endswith("local_service.dram.size"):
                dram_size = parse_size(value)

    meminfo: dict[str, int] = {}
    try:
        for raw in open("/proc/meminfo", encoding="utf-8"):
            key, _, rest = raw.partition(":")
            fields = rest.split()
            if fields:
                meminfo[key] = int(fields[0])
    except (OSError, ValueError) as exc:
        errors.append(f"无法读取 /proc/meminfo: {exc}")
        return

    total = meminfo.get("HugePages_Total", 0)
    free = meminfo.get("HugePages_Free", 0)
    page_kb = meminfo.get("Hugepagesize", 0)
    hugetlb_gib = meminfo.get("Hugetlb", 0) / (1024**2)
    avail_gib = meminfo.get("MemAvailable", 0) / (1024**2)

    need_pages: int | None = None
    pool_gib = 0.0
    if world_size and dram_size:
        pool_bytes = world_size * dram_size
        pool_gib = pool_bytes / (1024**3)
        if page_kb > 0:
            need_pages = math.ceil((pool_bytes + HUGEPAGE_HEADROOM_BYTES) / (page_kb * 1024))
    need_gib = (need_pages * page_kb / (1024**2)) if need_pages else 0.0

    mounted = False
    mount_type = ""
    mount_opts = ""
    try:
        for line in open("/proc/self/mounts", encoding="utf-8"):
            parts = line.split()
            if len(parts) >= 4 and parts[1] == "/dev/hugepages":
                mounted = True
                mount_type = parts[2]
                mount_opts = parts[3]
                break
    except OSError:
        pass

    compose_has_mount = False
    try:
        compose_has_mount = "/dev/hugepages:/dev/hugepages:rw" in open(
            os.path.join(ROOT, "compose.yaml"), encoding="utf-8"
        ).read()
    except OSError:
        pass

    residual = sorted(glob.glob("/dev/hugepages/memfabric_hybrid_*"))
    running = docker_running_names()
    project = (real.get("COMPOSE_PROJECT_NAME") or "").strip()
    project_running = bool(
        running and project and any(name.startswith(project + "-") for name in running)
    )

    node_info: list[tuple[str, int, int]] = []
    for path in sorted(glob.glob("/sys/devices/system/node/node*/hugepages/hugepages-2048kB")):
        match = re.search(r"node(\d+)", path)
        if not match:
            continue
        try:
            nr = int(open(os.path.join(path, "nr_hugepages"), encoding="utf-8").read().strip())
            fr = int(open(os.path.join(path, "free_hugepages"), encoding="utf-8").read().strip())
        except (OSError, ValueError):
            continue
        node_info.append((match.group(1), nr, fr))

    summary = (
        f"hugepages: required={str(required).lower()} "
        f"mount={mount_type or 'none'} opts={mount_opts or '-'} pagesize={page_kb}kB "
        f"total={total} free={free} hugetlb={hugetlb_gib:.1f}GiB "
        f"expected_pool={pool_gib:.1f}GiB need>={need_pages or '?'}pages({need_gib:.1f}GiB) "
        f"avail={avail_gib:.1f}GiB residual={len(residual)}"
    )

    if not required:
        if total == 0:
            print(
                "WARN: hugepages 未启用（HUGEPAGES_REQUIRED=false 且 HugePages_Total=0）；"
                "MemCache host_shm 将回退 /dev/shm，迁移完成后设 HUGEPAGES_REQUIRED=true",
                file=sys.stderr,
            )
        elif need_pages and total < need_pages:
            print(
                f"WARN: HugePages_Total={total} 小于建议 {need_pages} 页（{need_gib:.1f}GiB）；"
                "当前未强制校验",
                file=sys.stderr,
            )
        if not compose_has_mount:
            print("WARN: compose.yaml 未挂载 /dev/hugepages:/dev/hugepages:rw", file=sys.stderr)
        if residual:
            print(
                f"WARN: /dev/hugepages 存在残留文件（当前未强制校验）: {', '.join(residual)}",
                file=sys.stderr,
            )
        print(summary)
        if node_info:
            print("hugepages NUMA: " + " ".join(f"node{n}:{nr}/{fr}" for n, nr, fr in node_info))
        return

    if not (mounted and mount_type == "hugetlbfs"):
        errors.append("/dev/hugepages 未挂载为 hugetlbfs（需要 2M 大页；检查宿主 GRUB/挂载）")
    elif "pagesize=2M" not in mount_opts and page_kb != 2048:
        errors.append(
            f"/dev/hugepages 挂载参数未见 pagesize=2M（mount opts={mount_opts}，Hugepagesize={page_kb}kB）"
        )
    if page_kb != 2048:
        errors.append(f"Hugepagesize 期望 2048 kB（2M），当前 {page_kb} kB")
    if need_pages is None:
        errors.append("无法从 mmc-local.conf 计算大页需求（缺少 world_size 或 dram.size）")
    elif total < need_pages:
        errors.append(
            f"HugePages_Total={total} 不足：需要 ≥{need_pages} 页（{need_gib:.1f}GiB = "
            f"world_size×dram.size {pool_gib:.1f}GiB + 8GiB 余量），当前仅 "
            f"{total * page_kb / (1024**2):.1f}GiB；检查宿主 GRUB 参数并重启"
        )
    if not compose_has_mount:
        errors.append("compose.yaml 未给引擎挂载 /dev/hugepages:/dev/hugepages:rw")
    if residual and not project_running:
        errors.append(
            f"/dev/hugepages 残留文件: {', '.join(residual)}；"
            "执行 scripts/cleanup-hugepages.sh " + os.path.basename(conf) + " 或完整 make down/up 清理"
        )
    if node_info:
        nr_sum = sum(item[1] for item in node_info)
        if abs(nr_sum - total) > 0:
            print(
                f"WARN: NUMA nr_hugepages 合计 {nr_sum} 与 HugePages_Total={total} 不一致",
                file=sys.stderr,
            )
        active = [item for item in node_info if item[1] > 0]
        if len(active) < len(node_info):
            zero_nodes = ",".join(item[0] for item in node_info if item[1] == 0)
            print(
                f"WARN: 以下 NUMA 节点未分到大页: node{zero_nodes.replace(',', ',node')}",
                file=sys.stderr,
            )
        if active:
            lo = min(item[1] for item in active)
            hi = max(item[1] for item in active)
            if lo > 0 and hi > 4 * lo:
                print(
                    f"WARN: NUMA 大页分布明显不均（min={lo}, max={hi}）: "
                    + " ".join(f"node{n}:{nr}" for n, nr, _ in node_info),
                    file=sys.stderr,
                )
        if not project_running and not residual and total > free:
            print(
                f"WARN: HugePages_Free={free} < Total={total} 且无残留文件/本项目容器，"
                "可能有其他进程占用大页",
                file=sys.stderr,
            )
    if avail_gib < 32:
        errors.append(f"MemAvailable 仅 {avail_gib:.1f} GiB，预留大页后内存余量过低")
    elif avail_gib < 128:
        print(
            f"WARN: MemAvailable={avail_gib:.1f} GiB 偏低（建议大页预留后至少保留 128GiB 运行余量）",
            file=sys.stderr,
        )

    print(summary)
    if node_info:
        print("hugepages NUMA: " + " ".join(f"node{n}:{nr}/{fr}" for n, nr, fr in node_info))


def probe_compile_cache(real: dict[str, str], rt: dict[str, str], errors: list[str]) -> None:
    """镜像或 pin 的分支 HEAD 变化时清掉编译图缓存。

    torch_aot/inductor/npugraph/triton 产物的键不含 vllm-ascend commit，跨
    commit 复用会让 npugraph_ex 炸 "too many values to unpack"。戳
    = 镜像|vllm-ascend sha[|vllm sha]，与 engine/common.sh 的容器内兜底探针
    同格式；不一致时清四个编译目录并重写戳。ls-remote 失败只警告不清。
    """
    cache_root = real.get("CACHE_ROOT") or "/data/cache"
    image = real.get("VLLM_IMAGE") or parse_env(
        os.path.join(ROOT, "versions.env")
    ).get("VLLM_IMAGE", "unknown")
    parts = [image]
    if (rt.get("VLLM_ASCEND_BRANCH") or "").strip():
        sha = resolve_remote_sha(
            rt.get("VLLM_ASCEND_REPO", ""),
            rt["VLLM_ASCEND_BRANCH"],
            rt.get("VLLM_ASCEND_FETCH_PROXY", ""),
        )
        if sha is None:
            print("WARN: vllm-ascend ls-remote 失败，本次跳过编译缓存探针", file=sys.stderr)
            return
        parts.append(sha)
    else:
        parts.append("image-bundled")
    if (rt.get("VLLM_BRANCH") or "").strip():
        sha = resolve_remote_sha(
            rt.get("VLLM_REPO", ""), rt["VLLM_BRANCH"], rt.get("VLLM_FETCH_PROXY", "")
        )
        if sha is None:
            print("WARN: vllm ls-remote 失败，本次跳过编译缓存探针", file=sys.stderr)
            return
        parts.append(sha)
    stamp = "|".join(parts)

    stamp_file = os.path.join(cache_root, ".vllm-ascend-compile-sha")
    engine_gid = (real.get("ENGINE_GID") or "").strip()

    def fix_stamp_perms() -> None:
        try:
            st = os.stat(stamp_file)
            cur_mode = st.st_mode & 0o777
            if cur_mode != 0o664:
                os.chmod(stamp_file, 0o664)
            if engine_gid.isdigit() and st.st_gid != int(engine_gid):
                os.chown(stamp_file, -1, int(engine_gid))
        except OSError as exc:
            print(f"WARN: 无法设置编译戳 {stamp_file} 权限: {exc}", file=sys.stderr)

    try:
        with open(stamp_file, encoding="utf-8") as fh:
            old = fh.read().strip()
    except FileNotFoundError:
        old = None
    except OSError as exc:
        print(f"WARN: 无法读取编译戳 {stamp_file}: {exc}", file=sys.stderr)
        old = None
    if old == stamp:
        fix_stamp_perms()
        return

    # static-kernel 是 compose 里的 bind mount source：只清内容，不删目录本身，
    # 否则运行中容器持有的旧 inode 与新容器挂载的目录会分叉。
    for name in COMPILE_CACHE_DIRS:
        p = os.path.join(cache_root, name)
        try:
            if not os.path.lexists(p):
                continue
            if name == "static-kernel" and os.path.isdir(p) and not os.path.islink(p):
                for entry in os.scandir(p):
                    if entry.is_dir(follow_symlinks=False):
                        shutil.rmtree(entry.path)
                    else:
                        os.unlink(entry.path)
            elif os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p)
            else:
                os.unlink(p)
        except OSError as exc:
            print(f"WARN: 清理 {p} 失败，稍后尝试 root 兜底: {exc}", file=sys.stderr)

    def remaining() -> list[str]:
        out = []
        for name in COMPILE_CACHE_DIRS:
            p = os.path.join(cache_root, name)
            if not os.path.isdir(p):
                continue
            try:
                if os.listdir(p):
                    out.append(name)
            except OSError:
                out.append(name)
        return out

    leftover = remaining()
    if leftover:
        # 旧机制留下的 root 属主文件：宿主机用户删不动，借 root 容器清内容。
        cleanup = (
            "set -e; "
            "for n in triton vllm torch_extensions; do rm -rf \"/cache/$n\"; done; "
            "if [ -d /cache/static-kernel ]; then "
            "find /cache/static-kernel -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +; "
            "fi"
        )
        proc = subprocess.run(
            [
                "docker", "run", "--rm", "--entrypoint", "/bin/bash",
                "-v", f"{cache_root}:/cache", image, "-c", cleanup,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(
                f"WARN: root 容器清理缓存失败 rc={proc.returncode}: {proc.stderr.strip()[-200:]}",
                file=sys.stderr,
            )
        leftover = remaining()
    if leftover:
        errors.append(f"编译缓存清理后仍有残留: {', '.join(leftover)}（检查 {cache_root} 权限/挂载）")

    try:
        with open(stamp_file, "w", encoding="utf-8") as fh:
            fh.write(stamp + "\n")
        # 组可写：宿主部署用户（HwHiAiUser 组）和容器内 vllm 账号共用这份戳。
        fix_stamp_perms()
    except OSError as exc:
        errors.append(f"写入编译缓存戳 {stamp_file} 失败: {exc}")
    print(f"compile cache: 戳 {old or '无'} -> {stamp}；已清 {', '.join(COMPILE_CACHE_DIRS)}")


def main() -> int:
    if len(sys.argv) != 2:
        print("用法: check.py <host>", file=sys.stderr)
        return 2
    host = sys.argv[1]
    conf = os.path.join(ROOT, "hosts", host)
    env_file = os.path.join(conf, ".env")
    errors: list[str] = []

    if not os.path.isfile(env_file):
        print(f"缺少 {env_file}，先执行 make init HOST={host}", file=sys.stderr)
        return 2

    tmpl = parse_env(os.path.join(ROOT, "hosts", ".env.example"))
    real = parse_env(env_file)

    mode = (real.get("STACK_MODE") or "pd").strip().lower()
    if mode not in ("pd", "single"):
        errors.append(f"STACK_MODE 只能是 pd 或 single: {mode}")
        mode = "pd"

    missing = sorted(k for k in set(tmpl) - set(real) if applicable(k, mode))
    if missing:
        errors.append(f".env 缺少键: {', '.join(missing)}")

    unset = sorted(k for k, v in real.items() if "__" in v and applicable(k, mode))
    if unset:
        errors.append(f".env 仍有占位符: {', '.join(unset)}")

    if not os.path.isfile(os.path.join(ROOT, "env", "common.env")):
        errors.append("缺少 env/common.env")

    rt_tmpl_path = os.path.join(ROOT, "hosts", "runtime.env.example")
    rt_path = os.path.join(conf, "runtime.env")
    rt = parse_env(rt_path) if os.path.isfile(rt_path) else {}
    if os.path.isfile(rt_tmpl_path):
        rt_tmpl = parse_env(rt_tmpl_path)
        if not os.path.isfile(rt_path):
            errors.append("缺少 runtime.env")
        else:
            rt_real = parse_env(rt_path)
            missing_rt = sorted(set(rt_tmpl) - set(rt_real))
            if missing_rt:
                errors.append(f"runtime.env 缺少键: {', '.join(missing_rt)}")

    ensure_vllm_user(real, errors)
    ensure_engine_readable(conf, (real.get("ENGINE_GID") or "").strip(), errors)
    if not os.path.isfile("/etc/hccn.conf"):
        errors.append("宿主机缺少 /etc/hccn.conf（驱动网络配置），Mooncake HIXL 初始化会失败")
    probe_compile_cache(real, rt, errors)

    port_keys = ("S_PORT", "ROUTER_PORT", "METRICS_PORT") if mode == "single" else PORT_KEYS
    ports = {k: real.get(k, "") for k in port_keys}
    if any(not v for v in ports.values()):
        missing_ports = [k for k, v in ports.items() if not v]
        errors.append(f"端口未设置: {', '.join(missing_ports)}")
    elif len(set(ports.values())) != len(ports):
        errors.append(f"端口重复: {ports}")

    model_root = real.get("MODEL_ROOT", "")
    for key in ("MODEL", "DRAFT"):
        path = real.get(key, "")
        if not path:
            continue
        if not os.path.exists(path):
            errors.append(f"{key} 路径不存在: {path}")
        if model_root and not path.startswith(model_root.rstrip(os.sep) + os.sep):
            errors.append(f"{key} 不在 MODEL_ROOT={model_root} 之下，容器内不可见")
        elif os.path.isdir(path):
            make_world_readable(key, path, model_root, errors)

    required_json = set(JSON_FILES) if mode == "pd" else set()

    # @file 形式的参数值：容器内路径 /opt/vllm/... 映射回仓库根目录。
    # additional-config 允许逗号分隔多个文件，这里逐个校验。
    for key, value in real.items():
        if not applicable(key, mode):
            continue
        for raw in config_paths(key, value):
            path = localize("@" + raw)
            if not os.path.isfile(path):
                errors.append(f"{key} 指向的文件不存在: @{raw}")
            elif path.endswith(".json") and os.path.basename(path) not in required_json:
                try:
                    json.load(open(path, encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    errors.append(f"{key} 指向的 JSON 非法: @{raw}: {exc}")

    capture_keys = ("S_CAPTURE_MODE",) if mode == "single" else ("P_CAPTURE_MODE", "D_CAPTURE_MODE")
    for key in capture_keys:
        if not real.get(key):
            errors.append(f"{key} 未设置")

    for name in required_json:
        path = os.path.join(conf, name)
        if not os.path.isfile(path):
            errors.append(f"缺少 {name}")
            continue
        text = open(path, encoding="utf-8").read()
        hit = PLACEHOLDER.findall(text)
        if hit:
            errors.append(f"{name} 仍有占位符: {', '.join(sorted(set(hit)))}")
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"{name} 不是合法 JSON: {exc}")

    tp = int(real.get("COMMON_TP") or 0)

    kvp_path = os.path.join(conf, "kv-p.json")
    if mode == "pd" and os.path.isfile(kvp_path):
        try:
            kvp = json.load(open(kvp_path, encoding="utf-8"))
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
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"kv-p.json 结构异常: {exc}")

    # proxy 实现与 KV 传输入口必须配套（仅 PD 模式；single 固定走一跳拓扑）：
    #   - Mooncake V2 layerwise push 需要 D-first proxy；
    #   - AscendStore 的共享 layerwise buffer 需要 push 提供 slot-release fence。
    router_impl = (real.get("ROUTER_IMPL") or "pd").strip().lower()
    if mode == "pd" and router_impl not in ("pd", "layerwise"):
        errors.append(f"ROUTER_IMPL 只能是 pd 或 layerwise: {router_impl}")
    if mode == "pd" and router_impl in ("pd", "layerwise"):
        push: dict[str, bool] = {}
        store_layerwise: dict[str, bool] = {}
        for role, name in (("P", "kv-p.json"), ("D", "kv-d.json")):
            children = kv_children(os.path.join(conf, name))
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
                ROOT, "shim", "load_balance_proxy_layerwise_server_example.py"
            )
            if not os.path.isfile(proxy):
                errors.append(
                    "ROUTER_IMPL=layerwise 缺少 "
                    "shim/load_balance_proxy_layerwise_server_example.py"
                )
        elif any(push.values()):
            errors.append("Mooncake use_layerwise=true 需要 ROUTER_IMPL=layerwise")

    mmc_path = os.path.join(conf, "mmc-local.conf")
    if mode == "pd" and os.path.isfile(mmc_path):
        match = re.search(r"world_size\s*=\s*(\d+)", open(mmc_path, encoding="utf-8").read())
        if not match:
            errors.append("mmc-local.conf 缺少 world_size")
        elif int(match.group(1)) < tp * 2:
            errors.append(f"mmc-local.conf world_size 小于 TP*2={tp * 2}")

    if mode == "single" and real.get("S_KV_TRANSFER_CONFIG"):
        for name in ("mmc-local.conf", "mmc-meta.conf"):
            if not os.path.isfile(os.path.join(conf, name)):
                errors.append(f"启用 KV 池时缺少 {name}")
        kv_path = localize(real["S_KV_TRANSFER_CONFIG"])
        if os.path.isfile(kv_path):
            try:
                kv = json.load(open(kv_path, encoding="utf-8"))
                if kv.get("kv_connector") != "AscendStoreConnector" or kv.get("kv_role") != "kv_both":
                    errors.append("kv-single.json 应为 AscendStoreConnector + kv_role=kv_both")
            except json.JSONDecodeError:
                pass  # 语法错误已在上面的 @ 循环报告
        if os.path.isfile(mmc_path):
            match = re.search(r"world_size\s*=\s*(\d+)", open(mmc_path, encoding="utf-8").read())
            if not match:
                errors.append("mmc-local.conf 缺少 world_size")
            elif int(match.group(1)) < tp:
                errors.append(f"mmc-local.conf world_size 小于 TP={tp}")

    if mode == "single":
        host_yaml = os.path.join(conf, "host.yaml")
        if not os.path.isfile(host_yaml):
            errors.append("缺少 host.yaml")
        elif not re.search(r"^  single:", open(host_yaml, encoding="utf-8").read(), re.M):
            errors.append("host.yaml 缺少 single 服务的 devices 映射")

    check_hugepages(real, mode, conf, errors)

    if tp <= 0:
        errors.append("COMMON_TP 未设置")

    if mode == "pd" and tp > 0:
        # PreemptOffload 每个 rank 会在 /dev/shm 建 cpu_bytes_to_use_per_rank 大小的
        # memfabric 文件；必须小于容器私有 shm_size，否则启动/运行期会因 shm 不足失败。
        shm_size = parse_size(real.get("MMC_SHM_SIZE") or "320g")
        for name in ("kv-p.json", "kv-d.json"):
            child = kv_children(os.path.join(conf, name)).get("PreemptOffloadConnector") or {}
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

    def capture_summary(prefix: str) -> str:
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

    for prefix in (("S",) if mode == "single" else ("P", "D")):
        m = (effective_env(real, prefix, "CAPTURE_MODE") or "").upper()
        if m and m not in ("NONE", "FULL_DECODE_ONLY") and "FULL" not in m:
            if not (effective_env(real, prefix, "PREFILL_CAPTURE_TOKENS") or "").strip():
                print(
                    f"WARN: {prefix}_CAPTURE_MODE={m} 未设置 {prefix}_PREFILL_CAPTURE_TOKENS，"
                    f"仍会按 (spec+1)*i 抓 4..{4 * seqs} 的小网格，真实 prefill chunk 命中不到",
                    file=sys.stderr,
                )

    print(f"mode: {mode}")
    if mode == "single":
        print(f"capture grid: {capture_summary('S')}")
    else:
        print(f"capture grid: P={capture_summary('P')}；D={capture_summary('D')}")

    if errors:
        for item in errors:
            print(f"ERROR: {item}", file=sys.stderr)
        return 1
    print(f"check ok: hosts/{host}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
