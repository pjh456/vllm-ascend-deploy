"""scripts/init.sh 模板生成测试（临时仓库 + PATH stub，无 sudo/网络）。"""
from __future__ import annotations

import shutil
import stat
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

TEMPLATE_FILES = (
    ".env.example",
    "host.yaml.example",
    "runtime.env.example",
    "kv-p.json.example",
    "kv-d.json.example",
    "p-additional.json.example",
    "d-additional.json.example",
    "attention-d.json.example",
    "s-additional.json.example",
    "xlite.json.example",
    "engram.json.example",
    "kv-single.json.example",
    "mmc-local.conf.example",
    "mmc-meta.conf.example",
    "mooncake.json.example",
)


def _build_temp_repo(tmp_path):
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "hosts").mkdir()
    shutil.copy(REPO_ROOT / "scripts" / "init.sh", root / "scripts" / "init.sh")
    setup = root / "scripts" / "setup-vllm-user.sh"
    setup.write_text("#!/usr/bin/env bash\necho stub-setup \"$@\"\nexit 0\n", encoding="utf-8")
    setup.chmod(setup.stat().st_mode | stat.S_IXUSR)
    for name in TEMPLATE_FILES:
        shutil.copy(REPO_ROOT / "hosts" / name, root / "hosts" / name)
    (root / "versions.env.example").write_text("VLLM_IMAGE=img:1\n", encoding="utf-8")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    getent = fake_bin / "getent"
    getent.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == group && \"$2\" == HwHiAiUser ]]; then\n"
        "  echo 'HwHiAiUser:x:1000:'\n"
        "  exit 0\n"
        "fi\n"
        "exit 2\n",
        encoding="utf-8",
    )
    getent.chmod(0o755)
    return root, fake_bin


def _run(root, fake_bin, args):
    env = {"PATH": f"{fake_bin}:/usr/bin:/bin", "HOME": "/tmp"}
    return subprocess.run(
        ["bash", str(root / "scripts" / "init.sh"), *args],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
    )


def test_init_sh_generates_host_templates_and_refuses_overwrite(tmp_path):
    root, fake_bin = _build_temp_repo(tmp_path)
    proc = _run(root, fake_bin, ["h", "single"])
    assert proc.returncode == 0, proc.stderr
    conf = root / "hosts" / "h"
    env_text = (conf / ".env").read_text(encoding="utf-8")
    assert "HOST_ID=h" in env_text
    assert "COMPOSE_PROJECT_NAME=vllm-h" in env_text
    assert "STACK_MODE=single" in env_text
    assert "ENGINE_GID=1000" in env_text
    assert (root / "versions.env").exists()
    for name in (
        "host.yaml",
        "runtime.env",
        "kv-p.json",
        "kv-d.json",
        "p-additional.json",
        "d-additional.json",
        "attention-d.json",
        "s-additional.json",
        "kv-single.json",
        "mmc-local.conf",
        "mmc-meta.conf",
        "mooncake.json",
    ):
        assert (conf / name).exists(), name

    again = _run(root, fake_bin, ["h", "single"])
    assert again.returncode != 0
    assert "已存在" in again.stderr

    bad_mode = _run(root, fake_bin, ["h2", "invalid"])
    assert bad_mode.returncode != 0
    assert "MODE 只能是" in bad_mode.stderr
