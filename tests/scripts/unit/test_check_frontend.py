"""deploycheck 宿主适配器、hugepages 评估、权限动作与编译缓存探针单元测试。"""
from __future__ import annotations

import os
from pathlib import Path
import stat
from types import SimpleNamespace

from scripts.deploycheck import actions, compile_cache, hugepages
from scripts.deploycheck.host import Host


def test_hugepages_optional_warns_and_summary():
    real = {"HUGEPAGES_REQUIRED": "false", "COMPOSE_PROJECT_NAME": "vllm-h"}
    meminfo = {
        "HugePages_Total": 0,
        "HugePages_Free": 0,
        "Hugepagesize": 2048,
        "Hugetlb": 0,
        "MemAvailable": 200 * 1024 * 1024,
    }
    result = hugepages.evaluate_hugepages(
        real,
        "pd",
        "ock.mmc.local_service.world_size = 16\nock.mmc.local_service.dram.size = 64GB\n",
        meminfo=meminfo,
        mounts_text="",
        compose_text="/dev/hugepages:/dev/hugepages:rw",
        residual=[],
        running_names=[],
        node_info=[("0", 0, 0)],
    )
    assert result.errors == []
    assert any("hugepages 未启用" in w for w in result.warnings)
    assert result.summary and result.summary[0].startswith("hugepages: required=false")
    assert result.summary[1] == "hugepages NUMA: node0:0/0"


def test_hugepages_required_errors_and_warnings():
    real = {"HUGEPAGES_REQUIRED": "true", "COMPOSE_PROJECT_NAME": "vllm-h"}
    meminfo = {
        "HugePages_Total": 4,
        "HugePages_Free": 2,
        "Hugepagesize": 4096,
        "Hugetlb": 0,
        "MemAvailable": 16 * 1024 * 1024,
    }
    result = hugepages.evaluate_hugepages(
        real,
        "pd",
        "ock.mmc.local_service.world_size = 16\nock.mmc.local_service.dram.size = 64GB",
        meminfo=meminfo,
        mounts_text="",
        compose_text="no mount",
        residual=["/dev/hugepages/memfabric_hybrid_x"],
        running_names=[],
        node_info=[("0", 4, 2), ("1", 0, 0)],
        conf_name="1.2",
    )
    assert any("未挂载为 hugetlbfs" in e for e in result.errors)
    assert any("Hugepagesize 期望 2048" in e for e in result.errors)
    assert any("HugePages_Total=4 不足" in e for e in result.errors)
    assert any("compose.yaml 未给引擎挂载" in e for e in result.errors)
    assert any("cleanup-hugepages.sh 1.2" in e for e in result.errors)
    assert any("MemAvailable" in e for e in result.errors)
    assert any("NUMA" in w and "node1" in w for w in result.warnings)


def test_hugepages_invalid_flag_and_meminfo_error():
    result = hugepages.evaluate_hugepages(
        {"HUGEPAGES_REQUIRED": "maybe"},
        "pd",
        None,
        meminfo=None,
        meminfo_error="boom",
    )
    assert any("HUGEPAGES_REQUIRED 只能是" in e for e in result.errors)
    assert "无法读取 /proc/meminfo: boom" in result.errors
    assert hugepages.parse_mmc_conf(None) == (None, None)
    assert hugepages.parse_mmc_conf(
        "ock.mmc.local_service.world_size = 8\nock.mmc.local_service.dram.size = 2GB\n"
    ) == (8, 2 * 1024**3)
    assert hugepages.parse_mounts("/dev/hugepages /dev/hugepages hugetlbfs rw,pagesize=2M 0 0\n") == (
        True,
        "hugetlbfs",
        "rw,pagesize=2M",
    )


def test_make_world_readable_fixes_modes_and_rejects_escape():
    import tempfile

    base = Path(tempfile.mkdtemp(prefix="model-test-", dir="/tmp"))
    os.chmod(base, 0o755)
    try:
        model_root = base / "models"
        model_dir = model_root / "m"
        nested = model_dir / "sub"
        nested.mkdir(parents=True)
        os.chmod(model_root, 0o755)
        os.chmod(model_dir, 0o755)
        file_path = nested / "w.bin"
        file_path.write_text("x", encoding="utf-8")
        os.chmod(file_path, 0o600)
        os.chmod(nested, 0o700)
        errors = []
        printed = []
        actions.make_world_readable(
            "MODEL", str(model_dir), str(model_root), errors, print_fn=printed.append
        )
        assert errors == []
        assert stat.S_IMODE(os.stat(file_path).st_mode) & 0o004
        assert stat.S_IMODE(os.stat(nested).st_mode) & 0o001
        assert printed and "补权限 MODEL" in printed[0]

        outside = base / "outside"
        outside.mkdir()
        os.chmod(outside, 0o755)
        link = model_root / "escape"
        link.symlink_to(outside)
        errors2 = []
        actions.make_world_readable("MODEL", str(link), str(model_root), errors2)
        assert any("不在 MODEL_ROOT" in e or "符号链接逃逸" in e for e in errors2)

        missing = model_root / "missing"
        errors3 = []
        actions.make_world_readable("MODEL", str(missing), str(model_root), errors3)
        assert errors3  # stat 失败
    finally:
        import shutil

        shutil.rmtree(base, ignore_errors=True)


class _FakeHost:
    def __init__(self, *, group="HwHiAiUser:x:1000:", passwd_vllm="", passwd_uid="", euid=0, groups=None, run_rc=0):
        self.group = group
        self.passwd_vllm = passwd_vllm
        self.passwd_uid = passwd_uid
        self._euid = euid
        self._groups = groups or set()
        self.run_rc = run_rc
        self.runs = []

    def getent_group(self, gid):
        return self.group

    def getent_passwd(self, key):
        if key == "vllm":
            return self.passwd_vllm
        return self.passwd_uid

    def euid(self):
        return self._euid

    def groups(self):
        return self._groups

    def run(self, cmd, **kwargs):
        self.runs.append(cmd)
        return SimpleNamespace(returncode=self.run_rc, stdout="", stderr="")


def test_ensure_vllm_user_branches(tmp_path):
    real = {"ENGINE_UID": "1500", "ENGINE_GID": "1000"}
    errors = []
    actions.ensure_vllm_user(real, errors, host=_FakeHost(passwd_vllm="vllm:x:1500:1000::/home:/bin"), root=str(tmp_path))
    assert errors == []

    errors = []
    actions.ensure_vllm_user(real, errors, host=_FakeHost(group="Other:x:1000:"), root=str(tmp_path))
    assert any("必须指向 HwHiAiUser 组" in e for e in errors)

    errors = []
    host = _FakeHost(euid=1000, groups={2000})
    actions.ensure_vllm_user(real, errors, host=host, root=str(tmp_path))
    assert any("当前部署用户不在 HwHiAiUser" in e for e in errors)

    errors = []
    actions.ensure_vllm_user(
        real, errors, host=_FakeHost(passwd_vllm="vllm:x:1600:1000::/home:/bin"), root=str(tmp_path)
    )
    assert any("uid=1600" in e for e in errors)

    errors = []
    actions.ensure_vllm_user(
        real, errors, host=_FakeHost(passwd_uid="other:x:1500:1000::/home:/bin"), root=str(tmp_path)
    )
    assert any("已被账号 other 占用" in e for e in errors)

    errors = []
    host = _FakeHost(run_rc=0)
    # 模拟：创建前无 vllm，bash setup 成功后 getent 能查到该账号 -> 用有状态 fake
    class _StateHost(_FakeHost):
        created = False

        def getent_passwd(self, key):
            if key == "vllm":
                return "vllm:x:1500:1000::/home:/bin" if self.created else ""
            return ""

        def run(self, cmd, **kwargs):
            self.runs.append(cmd)
            self.created = True
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    host = _StateHost()
    actions.ensure_vllm_user(real, errors, host=host, root=str(tmp_path))
    assert errors == []
    assert host.runs and host.runs[0][0] == "bash"

    errors = []
    bad_host = _FakeHost(run_rc=1)
    actions.ensure_vllm_user(real, errors, host=bad_host, root=str(tmp_path))
    assert any("自动创建失败" in e for e in errors)

    errors = []
    actions.ensure_vllm_user({"ENGINE_UID": "0", "ENGINE_GID": "1000"}, errors, host=_FakeHost(), root=str(tmp_path))
    assert any("非零数字" in e for e in errors)


def test_ensure_engine_readable_handles_permissions(tmp_path):
    root = tmp_path
    for name in ("env", "engine", "shim", "hosts"):
        (root / name).mkdir()
    conf = root / "hosts" / "h"
    conf.mkdir()
    secret = conf / ".env"
    secret.write_text("A=1", encoding="utf-8")
    os.chmod(secret, 0o600)
    errors = []
    actions.ensure_engine_readable(str(conf), str(os.getgid()), errors, root=str(root))
    # 当前 gid 是文件所在组，补 group 读位应成功
    assert errors == []
    assert stat.S_IMODE(os.stat(secret).st_mode) & 0o040

    errors2 = []
    actions.ensure_engine_readable(str(conf), "not-a-gid", errors2, root=str(root))
    assert errors2 == []


def test_probe_compile_cache_clears_on_stamp_change_and_skips_remote_failure(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "versions.env").write_text("VLLM_IMAGE=img:1\n", encoding="utf-8")
    cache = tmp_path / "cache"
    for name in ("triton", "vllm", "static-kernel", "torch_extensions"):
        d = cache / name
        d.mkdir(parents=True)
        (d / "artifact").write_text("x", encoding="utf-8")
    (cache / "static-kernel" / "sub").mkdir()
    (cache / "static-kernel" / "sub" / "f").write_text("x", encoding="utf-8")

    class _FakeHost(Host):
        def __init__(self, root):
            super().__init__(root)
            self.remote = {"main": "abc123"}
            self.runs = []

        def resolve_remote_sha(self, repo, ref, proxy):
            return self.remote.get(ref)

        def run(self, cmd, **kwargs):
            self.runs.append(cmd)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    host = _FakeHost(str(root))
    real = {"CACHE_ROOT": str(cache), "ENGINE_GID": ""}
    rt = {"VLLM_ASCEND_BRANCH": "main", "VLLM_ASCEND_REPO": "repo"}
    errors = []
    printed = []
    warns = []
    compile_cache.probe_compile_cache(
        real, rt, errors, host=host, root=str(root), print_fn=printed.append, warn_fn=warns.append
    )
    assert errors == []
    assert warns == []
    assert printed and "abc123" in printed[0]
    stamp = cache / ".vllm-ascend-compile-sha"
    assert stamp.read_text(encoding="utf-8").strip() == "img:1|abc123"
    assert not (cache / "triton").exists()
    assert (cache / "static-kernel").exists()
    assert list((cache / "static-kernel").iterdir()) == []

    # 相同戳：不再清缓存也不再打印
    (cache / "triton").mkdir()
    (cache / "triton" / "keep").write_text("x", encoding="utf-8")
    errors2 = []
    printed2 = []
    compile_cache.probe_compile_cache(
        real, rt, errors2, host=host, root=str(root), print_fn=printed2.append, warn_fn=lambda m: None
    )
    assert errors2 == [] and printed2 == []
    assert (cache / "triton" / "keep").exists()

    # ls-remote 失败：只警告不清
    host.remote = {}
    errors3 = []
    warns3 = []
    compile_cache.probe_compile_cache(
        real, rt, errors3, host=host, root=str(root), warn_fn=warns3.append
    )
    assert errors3 == []
    assert any("ls-remote 失败" in w for w in warns3)
    assert (cache / "triton" / "keep").exists()


def test_probe_compile_cache_docker_fallback_when_leftover(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "versions.env").write_text("VLLM_IMAGE=img:1\n", encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    real = {"VLLM_IMAGE": "img:1", "CACHE_ROOT": str(cache), "ENGINE_GID": ""}

    class _StubbornHost(Host):
        def __init__(self, root):
            super().__init__(root)
            self.runs = []

        def run(self, cmd, **kwargs):
            self.runs.append(cmd)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    host = _StubbornHost(str(root))
    # 用预先遗留的目录模拟清理失败：static-kernel 在清理后仍有内容需要 docker fallback
    orig_rmtree = compile_cache.shutil.rmtree

    calls = {"n": 0}

    def fake_rmtree(path):
        calls["n"] += 1
        # 第一次不删除，模拟权限失败残留 -> 让 remaining 检测到；docker 后恢复真实删除
        if calls["n"] > 1:
            return orig_rmtree(path)

    compile_cache.shutil.rmtree = fake_rmtree
    try:
        (cache / "triton").mkdir()
        (cache / "triton" / "f").write_text("x", encoding="utf-8")
        errors = []
        compile_cache.probe_compile_cache(
            real, {}, errors, host=host, root=str(root), warn_fn=lambda m: None
        )
    finally:
        compile_cache.shutil.rmtree = orig_rmtree
    assert any(cmd[:2] == ["docker", "run"] for cmd in host.runs)
