"""把本地 git pin 冒烟测试接入 pytest（无网络，只用本地 file:// 仓库）。"""
from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_pin_git_source_smoke_script():
    script = REPO_ROOT / "tests" / "shell" / "test_pin_git_source.sh"
    proc = subprocess.run(
        ["bash", str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().endswith("OK") or "OK" in proc.stdout.splitlines()[-1]
