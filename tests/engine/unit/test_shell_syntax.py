"""Shell 脚本静态语法检查（bash -n）。"""
from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_all_shell_scripts_syntax():
    scripts = sorted(
        list((REPO_ROOT / "engine").glob("*.sh"))
        + list((REPO_ROOT / "scripts").glob("*.sh"))
        + list((REPO_ROOT / "scripts" / "quality").glob("*.sh"))
        + list((REPO_ROOT / "tests" / "shell").glob("*.sh"))
    )
    assert scripts
    for script in scripts:
        proc = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{script}: {proc.stderr}"
