"""编译缓存戳探针：外部 sha/清理动作通过 Host 注入，便于离线测试。"""
from __future__ import annotations

import os
import shutil

from .config import parse_env
from .host import Host

COMPILE_CACHE_DIRS = ("triton", "vllm", "static-kernel", "torch_extensions")


def probe_compile_cache(
    real: dict[str, str],
    rt: dict[str, str],
    errors: list[str],
    *,
    host: Host,
    root: str,
    print_fn=print,
    warn_fn=None,
) -> None:
    """镜像或 pin 的分支 HEAD 变化时清掉编译图缓存。

    torch_aot/inductor/npugraph/triton 产物的键不含 vllm-ascend commit，跨
    commit 复用会让 npugraph_ex 炸 "too many values to unpack"。戳
    = 镜像|vllm-ascend sha[|vllm sha]，与 engine/common.sh 的容器内兜底探针
    同格式；不一致时清四个编译目录并重写戳。ls-remote 失败只警告不清。
    """
    def warn(msg: str) -> None:
        if warn_fn is not None:
            warn_fn(msg)
        else:
            print(msg)

    cache_root = real.get("CACHE_ROOT") or "/data/cache"
    image = real.get("VLLM_IMAGE")
    if not image:
        versions_path = os.path.join(root, "versions.env")
        if host.isfile(versions_path):
            image = parse_env(versions_path).get("VLLM_IMAGE", "unknown")
        else:
            image = "unknown"
    parts = [image]
    if (rt.get("VLLM_ASCEND_BRANCH") or "").strip():
        sha = host.resolve_remote_sha(
            rt.get("VLLM_ASCEND_REPO", ""),
            rt["VLLM_ASCEND_BRANCH"],
            rt.get("VLLM_ASCEND_FETCH_PROXY", ""),
        )
        if sha is None:
            warn("WARN: vllm-ascend ls-remote 失败，本次跳过编译缓存探针")
            return
        parts.append(sha)
    else:
        parts.append("image-bundled")
    if (rt.get("VLLM_BRANCH") or "").strip():
        sha = host.resolve_remote_sha(
            rt.get("VLLM_REPO", ""), rt["VLLM_BRANCH"], rt.get("VLLM_FETCH_PROXY", "")
        )
        if sha is None:
            warn("WARN: vllm ls-remote 失败，本次跳过编译缓存探针")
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
            warn(f"WARN: 无法设置编译戳 {stamp_file} 权限: {exc}")

    try:
        with open(stamp_file, encoding="utf-8") as fh:
            old = fh.read().strip()
    except FileNotFoundError:
        old = None
    except OSError as exc:
        warn(f"WARN: 无法读取编译戳 {stamp_file}: {exc}")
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
            warn(f"WARN: 清理 {p} 失败，稍后尝试 root 兜底: {exc}")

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
        proc = host.run(
            [
                "docker", "run", "--rm", "--entrypoint", "/bin/bash",
                "-v", f"{cache_root}:/cache", image, "-c", cleanup,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            warn(
                f"WARN: root 容器清理缓存失败 rc={proc.returncode}: {proc.stderr.strip()[-200:]}"
            )
        leftover = remaining()
    if leftover:
        errors.append(
            f"编译缓存清理后仍有残留: {', '.join(leftover)}（检查 {cache_root} 权限/挂载）"
        )

    try:
        with open(stamp_file, "w", encoding="utf-8") as fh:
            fh.write(stamp + "\n")
        # 组可写：宿主部署用户（HwHiAiUser 组）和容器内 vllm 账号共用这份戳。
        fix_stamp_perms()
    except OSError as exc:
        errors.append(f"写入编译缓存戳 {stamp_file} 失败: {exc}")
    print_fn(f"compile cache: 戳 {old or '无'} -> {stamp}；已清 {', '.join(COMPILE_CACHE_DIRS)}")
