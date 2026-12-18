#!/usr/bin/env python3
"""Bind Ascend NPU SQ/CQ IRQ affinity from host root.

The engine container intentionally runs as an unprivileged user, so
vllm-ascend's own ``/proc/irq`` writes are skipped.  This host-side oneshot
applies the same topology-derived CPU partition as vllm-ascend's A2
``topo_affinity`` CPU binding and puts each NPU's SQ/CQ interrupts on the two
CPUs reserved for IRQ handling (pool[0] and pool[1]).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from collections import defaultdict


def run(cmd: list[str]) -> tuple[str, int]:
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return proc.stdout, proc.returncode


def run_retry(cmd: list[str], attempts: int = 60, delay: float = 2.0) -> str:
    last = ""
    for attempt in range(1, attempts + 1):
        env = os.environ.copy()
        env["LC_ALL"] = "C"
        env["LANG"] = "C"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
        last = f"rc={proc.returncode} stderr={proc.stderr.strip()}"
        if attempt < attempts:
            time.sleep(delay)
    raise RuntimeError(f"{' '.join(cmd)} failed after {attempts} attempts: {last}")


def parse_lscpu_output(out: str) -> tuple[dict[int, int], dict[int, list[int]]]:
    cpu_to_node: dict[int, int] = {}
    node_to_cpus: dict[int, list[int]] = defaultdict(list)
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        cpu, node = int(parts[0]), int(parts[1])
        cpu_to_node[cpu] = node
        node_to_cpus[node].append(cpu)
    if not cpu_to_node:
        raise RuntimeError("no CPU/NUMA topology found")
    return cpu_to_node, node_to_cpus


def cpu_node_map() -> tuple[dict[int, int], dict[int, list[int]]]:
    out, rc = run(["lscpu", "-e=CPU,NODE"])
    if rc != 0:
        raise RuntimeError("lscpu -e=CPU,NODE failed")
    return parse_lscpu_output(out)


def parse_topo_output(out: str) -> dict[int, list[int]]:
    affinity: dict[int, list[int]] = {}
    for line in out.splitlines():
        if not line.startswith("NPU"):
            continue
        parts = line.split()
        match = re.fullmatch(r"NPU(\d+)", parts[0])
        if not match:
            continue
        last = parts[-1]
        if not re.fullmatch(r"\d+(?:-\d+)?(?:,\s*\d+(?:-\d+)?)*", last):
            continue
        cpus: list[int] = []
        for part in last.split(","):
            if "-" in part:
                start, end = map(int, part.split("-"))
                cpus.extend(range(start, end + 1))
            else:
                cpus.append(int(part))
        affinity[int(match.group(1))] = cpus
    if not affinity:
        raise RuntimeError("no NPU CPU affinity found in npu-smi topo")
    return affinity


def topo_affinity() -> dict[int, list[int]]:
    out = run_retry(["npu-smi", "info", "-t", "topo"])
    return parse_topo_output(out)


def build_pools_from_affinity(
    cpu_to_node: dict[int, int],
    node_to_cpus: dict[int, list[int]],
    affinity: dict[int, list[int]],
) -> dict[int, list[int]]:
    numa_ids = sorted(node_to_cpus)
    raw_pools: dict[int, list[int]] = {}
    for npu, base in affinity.items():
        nodes = {cpu_to_node[c] for c in base if c in cpu_to_node}
        extended = set(base)
        if len(nodes) == 1:
            node = next(iter(nodes))
            next_index = (numa_ids.index(node) + 1) % len(numa_ids)
            extended.update(node_to_cpus[numa_ids[next_index]])
        raw_pools[npu] = sorted(extended)

    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for npu, cpus in raw_pools.items():
        groups[tuple(cpus)].append(npu)

    pools: dict[int, list[int]] = {}
    for key, npus in groups.items():
        cpus = list(key)
        npus = sorted(npus)
        per_npu = len(cpus) // len(npus)
        for index, npu in enumerate(npus):
            start = index * per_npu
            end = (index + 1) * per_npu if index < len(npus) - 1 else len(cpus)
            pools[npu] = cpus[start:end]
    return pools


def build_pools() -> dict[int, list[int]]:
    cpu_to_node, node_to_cpus = cpu_node_map()
    affinity = topo_affinity()
    return build_pools_from_affinity(cpu_to_node, node_to_cpus, affinity)


def sq_irqs(path: str = "/proc/interrupts") -> set[str]:
    irqs: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "sq_send_trigger_irq" in line:
                irq = line.split(":", 1)[0].strip()
                if irq.isdigit():
                    irqs.add(irq)
    return irqs


def npu_pci_address(npu: int) -> str:
    out = run_retry(["npu-smi", "info", "-t", "board", "-i", str(npu)], attempts=10, delay=1.0)
    for line in out.splitlines():
        if "PCIe Bus Info" in line:
            return line.split()[-1].lower()
    raise RuntimeError(f"PCIe Bus Info not found for NPU{npu}")


def write_affinity(irq: str, cpu: int, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{cpu}\n")
    actual = open(path, encoding="utf-8").read().strip()
    if actual != str(cpu):
        raise RuntimeError(f"IRQ {irq}: wrote CPU{cpu} to {path}, read back {actual!r}")


def main() -> int:
    pools = build_pools()
    sq = sq_irqs()
    if not sq:
        raise RuntimeError("no sq_send_trigger_irq found in /proc/interrupts")
    changed = 0
    for npu in sorted(pools):
        cpus = pools[npu]
        if len(cpus) < 2:
            raise RuntimeError(f"NPU{npu}: CPU pool has fewer than 2 CPUs: {cpus}")
        sq_cpu, cq_cpu = cpus[0], cpus[1]
        pci = npu_pci_address(npu)
        msi_dir = f"/sys/bus/pci/devices/{pci}/msi_irqs"
        msi = set(os.listdir(msi_dir))
        hits = sorted(sq & msi, key=int)
        if not hits:
            print(f"NPU{npu} ({pci}): no SQ IRQ found, skipped", file=sys.stderr)
            continue
        irq = hits[0]
        cq_irq = str(int(irq) + 1)
        write_affinity(irq, sq_cpu, f"/proc/irq/{irq}/smp_affinity_list")
        write_affinity(cq_irq, cq_cpu, f"/proc/irq/{cq_irq}/smp_affinity_list")
        changed += 1
        print(
            f"NPU{npu} (PCI {pci}): sq_send_trigger_irq IRQ {irq} -> CPU{sq_cpu}, "
            f"cq_update_irq IRQ {cq_irq} -> CPU{cq_cpu}"
        )
    if changed == 0:
        raise RuntimeError("no NPU SQ IRQ affinity was applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
