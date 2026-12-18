"""宿主环境适配器：把文件、/proc、/sys、docker、git、getent 访问收拢到可替换接口。"""
from __future__ import annotations

import glob
import os
import subprocess

from .config import ROOT


class Host:
    """默认实现直接访问当前宿主机；测试可子类化/替换方法。"""

    def __init__(self, root: str = ROOT) -> None:
        self.root = root

    # ---- 文件系统 -----------------------------------------------------------
    def exists(self, path: str) -> bool:
        return os.path.exists(path)

    def isfile(self, path: str) -> bool:
        return os.path.isfile(path)

    def isdir(self, path: str) -> bool:
        return os.path.isdir(path)

    def read_text(self, path: str) -> str:
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    # ---- 宿主探测 -----------------------------------------------------------
    def meminfo(self) -> dict[str, int]:
        info: dict[str, int] = {}
        for raw in self.read_text("/proc/meminfo").splitlines():
            key, _, rest = raw.partition(":")
            fields = rest.split()
            if fields:
                info[key] = int(fields[0])
        return info

    def mounts_text(self) -> str:
        try:
            return self.read_text("/proc/self/mounts")
        except OSError:
            return ""

    def compose_text(self, root: str) -> str | None:
        try:
            return self.read_text(os.path.join(root, "compose.yaml"))
        except OSError:
            return None

    def residual_hugepages(self, directory: str = "/dev/hugepages") -> list[str]:
        return sorted(glob.glob(os.path.join(directory, "memfabric_hybrid_*")))

    def node_hugepages(self) -> list[tuple[str, int, int]]:
        node_info: list[tuple[str, int, int]] = []
        for path in sorted(
            glob.glob("/sys/devices/system/node/node*/hugepages/hugepages-2048kB")
        ):
            import re

            match = re.search(r"node(\d+)", path)
            if not match:
                continue
            try:
                nr = int(
                    self.read_text(os.path.join(path, "nr_hugepages")).strip()
                )
                fr = int(
                    self.read_text(os.path.join(path, "free_hugepages")).strip()
                )
            except (OSError, ValueError):
                continue
            node_info.append((match.group(1), nr, fr))
        return node_info

    # ---- 外部命令 -----------------------------------------------------------
    def run(self, cmd: list[str], **kwargs):
        return subprocess.run(cmd, **kwargs)

    def euid(self) -> int:
        return os.geteuid()

    def groups(self) -> set[int]:
        return set(os.getgroups()) | {os.getegid()}

    def getent_group(self, gid: str) -> str:
        return self.run(
            ["getent", "group", gid], capture_output=True, text=True
        ).stdout.strip()

    def getent_passwd(self, key: str) -> str:
        return self.run(
            ["getent", "passwd", key], capture_output=True, text=True
        ).stdout.strip()

    def docker_running_names(self) -> list[str] | None:
        try:
            proc = self.run(
                ["docker", "ps", "--format", "{{.Names}}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0:
            return None
        return [name.strip() for name in proc.stdout.splitlines() if name.strip()]

    def resolve_remote_sha(self, repo: str, ref: str, proxy: str) -> str | None:
        """ls-remote 解析分支 HEAD；失败返回 None（调用方决定跳过还是报错）。"""
        if not repo or not ref:
            return None
        env = dict(os.environ)
        if proxy:
            env["https_proxy"] = env["http_proxy"] = proxy
        try:
            proc = self.run(
                ["git", "ls-remote", repo, ref],
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )
        except (subprocess.TimeoutExpired, OSError):
            return None
        parts = proc.stdout.split()
        return parts[0] if parts else None
