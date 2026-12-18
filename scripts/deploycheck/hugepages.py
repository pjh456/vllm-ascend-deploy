"""MemCache host_shm hugepages 检查：纯解析与纯评估，宿主数据由调用方传入。"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .config import parse_size

HUGEPAGE_HEADROOM_BYTES = 8 * 1024**3


@dataclass
class HugepagesResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: list[str] = field(default_factory=list)


def parse_mmc_conf(text: str | None) -> tuple[int | None, int | None]:
    world_size: int | None = None
    dram_size: int | None = None
    if not text:
        return world_size, dram_size
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if key.endswith("local_service.world_size") and value.isdigit():
            world_size = int(value)
        elif key.endswith("local_service.dram.size"):
            dram_size = parse_size(value)
    return world_size, dram_size


def parse_mounts(text: str) -> tuple[bool, str, str]:
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[1] == "/dev/hugepages":
            return True, parts[2], parts[3]
    return False, "", ""


def evaluate_hugepages(
    real: dict[str, str],
    mode: str,
    mmc_text: str | None,
    *,
    meminfo: dict[str, int] | None,
    meminfo_error: str | None = None,
    mounts_text: str = "",
    compose_text: str | None = None,
    residual: list[str] | None = None,
    running_names: list[str] | None = None,
    node_info: list[tuple[str, int, int]] | None = None,
    conf_name: str = "",
) -> HugepagesResult:
    result = HugepagesResult()
    residual = residual or []
    node_info = node_info or []

    raw_flag = (real.get("HUGEPAGES_REQUIRED") or "false").strip().lower()
    if raw_flag in ("1", "true", "yes", "on"):
        required = True
    elif raw_flag in ("0", "false", "no", "off", ""):
        required = False
    else:
        result.errors.append(f"HUGEPAGES_REQUIRED 只能是 true/false: {raw_flag!r}")
        required = False

    world_size, dram_size = parse_mmc_conf(mmc_text)

    if meminfo is None:
        result.errors.append(f"无法读取 /proc/meminfo: {meminfo_error}")
        return result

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
            need_pages = math.ceil(
                (pool_bytes + HUGEPAGE_HEADROOM_BYTES) / (page_kb * 1024)
            )
    need_gib = (need_pages * page_kb / (1024**2)) if need_pages else 0.0

    mounted, mount_type, mount_opts = parse_mounts(mounts_text)
    compose_has_mount = bool(
        compose_text and "/dev/hugepages:/dev/hugepages:rw" in compose_text
    )
    project = (real.get("COMPOSE_PROJECT_NAME") or "").strip()
    project_running = bool(
        running_names
        and project
        and any(name.startswith(project + "-") for name in running_names)
    )

    summary = (
        f"hugepages: required={str(required).lower()} "
        f"mount={mount_type or 'none'} opts={mount_opts or '-'} pagesize={page_kb}kB "
        f"total={total} free={free} hugetlb={hugetlb_gib:.1f}GiB "
        f"expected_pool={pool_gib:.1f}GiB need>={need_pages or '?'}pages({need_gib:.1f}GiB) "
        f"avail={avail_gib:.1f}GiB residual={len(residual)}"
    )

    def add_numa_lines() -> None:
        if node_info:
            result.summary.append(
                "hugepages NUMA: "
                + " ".join(f"node{n}:{nr}/{fr}" for n, nr, fr in node_info)
            )

    if not required:
        if total == 0:
            result.warnings.append(
                "hugepages 未启用（HUGEPAGES_REQUIRED=false 且 HugePages_Total=0）；"
                "MemCache host_shm 将回退 /dev/shm，迁移完成后设 HUGEPAGES_REQUIRED=true"
            )
        elif need_pages and total < need_pages:
            result.warnings.append(
                f"HugePages_Total={total} 小于建议 {need_pages} 页（{need_gib:.1f}GiB）；"
                "当前未强制校验"
            )
        if not compose_has_mount:
            result.warnings.append("compose.yaml 未挂载 /dev/hugepages:/dev/hugepages:rw")
        if residual:
            result.warnings.append(
                f"/dev/hugepages 存在残留文件（当前未强制校验）: {', '.join(residual)}"
            )
        result.summary.append(summary)
        add_numa_lines()
        return result

    if not (mounted and mount_type == "hugetlbfs"):
        result.errors.append(
            "/dev/hugepages 未挂载为 hugetlbfs（需要 2M 大页；检查宿主 GRUB/挂载）"
        )
    elif "pagesize=2M" not in mount_opts and page_kb != 2048:
        result.errors.append(
            f"/dev/hugepages 挂载参数未见 pagesize=2M（mount opts={mount_opts}，Hugepagesize={page_kb}kB）"
        )
    if page_kb != 2048:
        result.errors.append(f"Hugepagesize 期望 2048 kB（2M），当前 {page_kb} kB")
    if need_pages is None:
        result.errors.append("无法从 mmc-local.conf 计算大页需求（缺少 world_size 或 dram.size）")
    elif total < need_pages:
        result.errors.append(
            f"HugePages_Total={total} 不足：需要 ≥{need_pages} 页（{need_gib:.1f}GiB = "
            f"world_size×dram.size {pool_gib:.1f}GiB + 8GiB 余量），当前仅 "
            f"{total * page_kb / (1024**2):.1f}GiB；检查宿主 GRUB 参数并重启"
        )
    if not compose_has_mount:
        result.errors.append("compose.yaml 未给引擎挂载 /dev/hugepages:/dev/hugepages:rw")
    if residual and not project_running:
        result.errors.append(
            f"/dev/hugepages 残留文件: {', '.join(residual)}；"
            "执行 scripts/cleanup-hugepages.sh " + (conf_name or "<host>")
            + " 或完整 make down/up 清理"
        )
    if node_info:
        nr_sum = sum(item[1] for item in node_info)
        if abs(nr_sum - total) > 0:
            result.warnings.append(
                f"NUMA nr_hugepages 合计 {nr_sum} 与 HugePages_Total={total} 不一致"
            )
        active = [item for item in node_info if item[1] > 0]
        if len(active) < len(node_info):
            zero_nodes = ",".join(item[0] for item in node_info if item[1] == 0)
            result.warnings.append(
                f"以下 NUMA 节点未分到大页: node{zero_nodes.replace(',', ',node')}"
            )
        if active:
            lo = min(item[1] for item in active)
            hi = max(item[1] for item in active)
            if lo > 0 and hi > 4 * lo:
                result.warnings.append(
                    f"NUMA 大页分布明显不均（min={lo}, max={hi}）: "
                    + " ".join(f"node{n}:{nr}" for n, nr, _ in node_info)
                )
        if not project_running and not residual and total > free:
            result.warnings.append(
                f"HugePages_Free={free} < Total={total} 且无残留文件/本项目容器，"
                "可能有其他进程占用大页"
            )
    if avail_gib < 32:
        result.errors.append(f"MemAvailable 仅 {avail_gib:.1f} GiB，预留大页后内存余量过低")
    elif avail_gib < 128:
        result.warnings.append(
            f"MemAvailable={avail_gib:.1f} GiB 偏低（建议大页预留后至少保留 128GiB 运行余量）"
        )

    result.summary.append(summary)
    add_numa_lines()
    return result
