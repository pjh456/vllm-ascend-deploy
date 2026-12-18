"""scripts/check.py CLI 集成测试：临时仓库 + FakeHost，不触碰真实宿主。"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

from scripts import check as check_cli
from scripts.deploycheck.config import ROOT as REPO_ROOT
from scripts.deploycheck.host import Host


class FakeHost(Host):
    def __init__(self, root: str):
        super().__init__(root)
        self.runs = []

    def isfile(self, path: str) -> bool:
        if path == "/etc/hccn.conf":
            return True
        return super().isfile(path)

    def euid(self) -> int:
        return 0

    def getent_group(self, gid: str) -> str:
        return "HwHiAiUser:x:1000:" if gid == "1000" else ""

    def getent_passwd(self, key: str) -> str:
        if key == "vllm":
            return "vllm:x:1500:1000::/home/vllm:/usr/sbin/nologin"
        return ""

    def run(self, cmd, **kwargs):
        self.runs.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def meminfo(self) -> dict[str, int]:
        return {
            "HugePages_Total": 0,
            "HugePages_Free": 0,
            "Hugepagesize": 2048,
            "Hugetlb": 0,
            "MemAvailable": 200 * 1024 * 1024,
        }

    def mounts_text(self) -> str:
        return ""

    def residual_hugepages(self, directory="/dev/hugepages"):
        return []

    def node_hugepages(self):
        return []

    def docker_running_names(self):
        return []

    def compose_text(self, root: str):
        return "/dev/hugepages:/dev/hugepages:rw"

    def resolve_remote_sha(self, repo, ref, proxy):
        return "sha123"


def _build_repo(tmp_root: Path, model_root: Path, *, mode: str = "pd", host: str = "h"):
    tmp_root.mkdir(parents=True, exist_ok=True)
    os.chmod(tmp_root, 0o755)
    root = tmp_root / "repo"
    root.mkdir()
    os.chmod(root, 0o755)
    (root / "hosts").mkdir()
    os.chmod(root / "hosts", 0o755)
    (root / "env").mkdir()
    (root / "engine").mkdir()
    (root / "shim").mkdir()
    for d in ("env", "engine", "shim"):
        (root / d).mkdir(exist_ok=True)
    (root / "hosts" / ".env.example").write_text(
        (Path(REPO_ROOT) / "hosts" / ".env.example").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (root / "hosts" / "runtime.env.example").write_text(
        (Path(REPO_ROOT) / "hosts" / "runtime.env.example").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    conf = root / "hosts" / host
    conf.mkdir()
    env_text = (Path(REPO_ROOT) / "hosts" / ".env.example").read_text(encoding="utf-8")
    replacements = {
        "__HOST__": host,
        "__BIND_IP__": "127.0.0.1",
        "__NIC__": "eth0",
        "__MODEL_ROOT__": str(model_root),
        "__MODEL_PATH__": str(model_root / "m"),
        "__SERVED_NAME__": "m",
        "__CACHE_ROOT__": str(root / "cache"),
    }
    for key, value in replacements.items():
        env_text = env_text.replace(key, value)
    env_text = env_text.replace("STACK_MODE=pd", f"STACK_MODE={mode}")
    (conf / ".env").write_text(env_text, encoding="utf-8")
    (conf / "runtime.env").write_text(
        (Path(REPO_ROOT) / "hosts" / "runtime.env.example").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    src_hosts = Path(REPO_ROOT) / "hosts"
    for src in src_hosts.glob("*.example"):
        if src.name in (".env.example", "runtime.env.example"):
            continue
        target_name = src.name[:-len(".example")]
        content = src.read_text(encoding="utf-8")
        content = content.replace("__BIND_IP__", "127.0.0.1").replace("__HOST__", host)
        (conf / target_name).write_text(content, encoding="utf-8")
    (root / "env" / "common.env").write_text("OMP_NUM_THREADS=1\n", encoding="utf-8")
    (root / "versions.env").write_text("VLLM_IMAGE=img:1\n", encoding="utf-8")
    (root / "cache").mkdir()
    shutil.copy(Path(REPO_ROOT) / "compose.yaml", root / "compose.yaml")
    model_root.mkdir(exist_ok=True)
    os.chmod(model_root, 0o755)
    (model_root / "m").mkdir(exist_ok=True)
    os.chmod(model_root / "m", 0o755)
    (model_root / "m" / "config.json").write_text("{}", encoding="utf-8")
    os.chmod(model_root / "m" / "config.json", 0o644)
    return root, conf


def _run(root: Path, host: str = "h"):
    fake = FakeHost(str(root))
    outputs: list[str] = []
    warnings: list[str] = []
    rc = check_cli.main(
        ["check.py", host],
        root=str(root),
        host=fake,
        warn_fn=warnings.append,
        out_fn=outputs.append,
    )
    return rc, outputs, warnings, fake


def test_check_cli_pd_and_single_success(tmp_path):
    model_root = Path(tempfile.mkdtemp(prefix="check-model-", dir="/tmp"))
    try:
        root, _ = _build_repo(tmp_path, model_root, mode="pd")
        rc, outputs, warnings, fake = _run(root)
        assert rc == 0
        assert any("mode: pd" in line for line in outputs)
        assert any("check ok: hosts/h" in line for line in outputs)
        assert any("capture grid: P=" in line for line in outputs)
        assert any("hugepages: required=false" in line for line in outputs)
        assert fake.runs == []

        root_single, _ = _build_repo(tmp_path / "s", model_root, mode="single")
        rc2, outputs2, warnings2, _ = _run(root_single)
        assert rc2 == 0
        assert any("mode: single" in line for line in outputs2)
        assert any("capture grid: decode request" in line for line in outputs2)
    finally:
        shutil.rmtree(model_root, ignore_errors=True)


def test_check_cli_usage_and_missing_env(tmp_path):
    assert check_cli.main(["check.py"]) == 2
    rc, out, warn, _ = _run(tmp_path / "empty-root")
    # missing hosts dir -> missing .env -> prints and returns 2
    assert rc == 2
    assert check_cli.main(["check.py", "h"], root=str(tmp_path / "nope"), host=FakeHost(str(tmp_path))) == 2


def test_check_cli_reports_config_errors(tmp_path):
    model_root = Path(tempfile.mkdtemp(prefix="check-model-", dir="/tmp"))
    try:
        root, conf = _build_repo(tmp_path, model_root, mode="pd")
        env = conf / ".env"
        text = env.read_text(encoding="utf-8").replace("ROUTER_PORT=8080", "ROUTER_PORT=8100")
        env.write_text(text, encoding="utf-8")
        rc, outputs, warnings, _ = _run(root)
        assert rc == 1
        err_text = "\n".join(warnings)
        # errors are printed to stderr directly in main; capture via redirect
    finally:
        shutil.rmtree(model_root, ignore_errors=True)


def test_check_cli_returns_error_and_prints_to_stderr(tmp_path, capsys):
    model_root = Path(tempfile.mkdtemp(prefix="check-model-", dir="/tmp"))
    try:
        root, conf = _build_repo(tmp_path, model_root, mode="pd")
        env = conf / ".env"
        env.write_text(
            env.read_text(encoding="utf-8").replace("ROUTER_PORT=8080", "ROUTER_PORT=8100"),
            encoding="utf-8",
        )
        rc, outputs, warnings, _ = _run(root)
        captured = capsys.readouterr()
        assert rc == 1
        assert "端口重复" in captured.err

        # router_impl 配套错误
        root2, conf2 = _build_repo(tmp_path / "r2", model_root, mode="pd")
        kvp = conf2 / "kv-p.json"
        kvp.write_text(
            kvp.read_text(encoding="utf-8").replace('"use_layerwise": false', '"use_layerwise": true'),
            encoding="utf-8",
        )
        kv_d = conf2 / "kv-d.json"
        kv_d.write_text(
            kv_d.read_text(encoding="utf-8").replace('"use_layerwise": false', '"use_layerwise": true'),
            encoding="utf-8",
        )
        rc2, _, _, _ = _run(root2)
        assert rc2 == 1
        captured2 = capsys.readouterr()
        assert "ROUTER_IMPL=layerwise" in captured2.err

        # 单个 JSON 里仍有占位符
        root3, conf3 = _build_repo(tmp_path / "r3", model_root, mode="pd")
        (conf3 / "p-additional.json").write_text('{"x":"__PLACEHOLDER__"}', encoding="utf-8")
        rc3, _, _, _ = _run(root3)
        assert rc3 == 1
        assert "仍有占位符" in capsys.readouterr().err
    finally:
        shutil.rmtree(model_root, ignore_errors=True)
