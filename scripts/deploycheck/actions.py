"""需要修改宿主机状态的检查/修复动作（可注入 Host 与打印函数）。"""
from __future__ import annotations

import os
import stat

from .config import ROOT
from .host import Host


def make_world_readable(
    key: str,
    path: str,
    model_root: str,
    errors: list[str],
    *,
    print_fn=print,
) -> None:
    """引擎以非 root 账号运行；模型文件/目录若是 0600/0700，加载时会 FileNotFoundError。
    检查 MODEL_ROOT、中间父目录、模型目录自身及整棵树，就地补 other 读/遍历位，
    并拒绝符号链接逃逸出 MODEL_ROOT。"""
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
        print_fn(f"补权限 {key}: {len(fixed)} 项（如 {fixed[0]}）")


def ensure_vllm_user(
    real: dict[str, str],
    errors: list[str],
    *,
    host: Host,
    root: str = ROOT,
) -> None:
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
        grp = host.getent_group(gid)
        if not grp:
            errors.append(f"ENGINE_GID={gid} 在宿主机不存在（应为 HwHiAiUser 组 gid）")
        elif grp.split(":", 1)[0] != "HwHiAiUser":
            errors.append(
                f"ENGINE_GID={gid} 对应宿主机组 {grp.split(':', 1)[0]}，必须指向 HwHiAiUser 组"
            )
        try:
            # root 启动的 systemd 服务天然可以清理缓存；只约束普通部署用户。
            if host.euid() != 0:
                user_groups = host.groups()
                if int(gid) not in user_groups:
                    errors.append(
                        f"当前部署用户不在 HwHiAiUser(gid={gid}) 组，无法直接清理缓存；"
                        "执行 sudo usermod -aG HwHiAiUser \"$USER\" 后重新登录"
                    )
        except OSError:
            pass

    entry = host.getent_passwd("vllm")
    if entry:
        fields = entry.split(":")
        cur_uid = fields[2] if len(fields) > 2 else "?"
        if cur_uid == uid:
            return
        errors.append(f"宿主机账号 vllm 的 uid={cur_uid} 与 ENGINE_UID={uid} 不一致")
        return
    occupant = host.getent_passwd(uid)
    if occupant:
        errors.append(
            f"ENGINE_UID={uid} 已被账号 {occupant.split(':', 1)[0]} 占用；"
            "专用 vllm 账号需要空闲 uid"
        )
        return
    script = os.path.join(root, "scripts", "setup-vllm-user.sh")
    if host.run(["bash", script, uid]).returncode != 0:
        errors.append(
            f"ENGINE_UID={uid} 无对应账号且自动创建失败：手动跑 scripts/setup-vllm-user.sh {uid}"
        )
        return
    entry = host.getent_passwd("vllm")
    if not entry or entry.split(":")[2] != uid:
        errors.append(f"自动创建 vllm 账号后校验失败（期望 uid={uid}）")


def ensure_engine_readable(
    conf_dir: str,
    gid_text: str,
    errors: list[str],
    *,
    root: str = ROOT,
) -> None:
    """确保引擎账号（主 gid=ENGINE_GID）能读 hosts 配置及 engine/shim/env 脚本。"""
    if not gid_text.isdigit():
        return
    gid = int(gid_text)
    bases = [
        conf_dir,
        os.path.join(root, "env"),
        os.path.join(root, "engine"),
        os.path.join(root, "shim"),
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
    for p in (root, os.path.join(root, "hosts")):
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
