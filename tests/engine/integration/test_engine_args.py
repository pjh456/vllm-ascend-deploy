"""Engine shell 参数生成与 DRY_RUN 子进程测试（无 NPU/Docker/网络）。"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
ENGINE = REPO_ROOT / "engine"


def _bash(script: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    full_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": env.get("HOME", "/tmp"),
        **env,
    }
    return subprocess.run(
        ["bash", str(ENGINE / script)],
        env=full_env,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )


def _run_lib(code: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    full_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": env.get("HOME", "/tmp"),
        **env,
    }
    return subprocess.run(
        ["bash", "-c", f"set -euo pipefail; source {ENGINE / 'lib.sh'}; {code}"],
        env=full_env,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )


def test_lib_sh_source_is_side_effect_free_and_pure_functions_work():
    proc = _run_lib(
        'effective P MAX_NUM_SEQS; echo; capture_sizes 3 2; '
        'prefill_capture_sizes 3 2 "8192，4096"; '
        'compilation_config FULL_DECODE_ONLY 3 2',
        {"P_MAX_NUM_SEQS": "8", "COMMON_MAX_NUM_SEQS": "4", "MAX_NUM_SEQS": "99"},
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert lines[0] == "8"
    assert lines[1] == "3,6,9"
    assert lines[2] == "4096,8192"
    assert json.loads(lines[3]) == {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "prefill_cudagraph_capture_token_sizes": [],
        "decode_cudagraph_capture_request_sizes": [1, 2, 3],
    }

    # 无 HOST_ID/BIND_IP/NIC/MODEL 也能安全 source（common.sh 才要求这些）
    proc2 = subprocess.run(
        ["bash", "-c", f"set -euo pipefail; source {ENGINE / 'lib.sh'}; echo ok"],
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp"},
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 0 and proc2.stdout.strip() == "ok"


def test_build_args_precedence_alias_bool_and_file_merge(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text('{"x":{"a":1,"b":2},"arr":[1]}', encoding="utf-8")
    b.write_text('{"x":{"b":3},"arr":[2]}', encoding="utf-8")
    env = {
        "COMMON_SERVED_NAME": "common-name",
        "P_SERVED_NAME": "prefill-name",
        "COMMON_TP": "4",
        "COMMON_ENABLE_PREFIX_CACHING": "true",
        "P_ENABLE_CHUNKED_PREFILL": "false",
        "P_EMPTY_VALUE": "",
        "P_NPUS": "0,1,2,3",
        "P_SPEC_TOKENS": "6",
        "P_SPEC_INDEX_SHARE": "true",
        "P_ADDITIONAL_CONFIG": f"@{a},@{b}",
        "COMMON_TOOL_PARSER": "qwen3_coder",
        "D_TOOL_PARSER": "decode-parser",
        "COMMON_MM_DEVICE_DO_NORMALIZE": "false",
    }
    proc = _run_lib(
        'build_args P; printf "%s\\n" "${ARGS[@]}"',
        env,
    )
    assert proc.returncode == 0, proc.stderr
    tokens = proc.stdout.splitlines()
    assert "--served-model-name" in tokens
    assert "prefill-name" in tokens
    assert "common-name" not in tokens
    assert tokens[tokens.index("--tensor-parallel-size") + 1] == "4"
    assert "--enable-prefix-caching" in tokens
    assert "--enable-chunked-prefill" not in tokens
    assert "--empty-value" not in tokens
    assert "--npus" not in tokens
    assert "--spec-tokens" not in tokens
    assert "--spec-index-share" not in tokens
    assert tokens[tokens.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert "--no-mm-device-do-normalize" in tokens
    merged = json.loads(tokens[tokens.index("--additional-config") + 1])
    assert merged == {"x": {"a": 1, "b": 3}, "arr": [2]}

    proc_d = _run_lib('build_args D; printf "%s\\n" "${ARGS[@]}"', env)
    assert proc_d.returncode == 0
    tokens_d = proc_d.stdout.splitlines()
    assert tokens_d[tokens_d.index("--tool-call-parser") + 1] == "decode-parser"


def test_prefill_dry_run_outputs_expected_cli():
    env = {
        "HOME": "/tmp",
        "DRY_RUN": "1",
        "HOST_ID": "h",
        "BIND_IP": "127.0.0.1",
        "NIC": "eth0",
        "MODEL": "/models/m",
        "P_PORT": "8100",
        "P_NPUS": "0,1",
        "P_MAX_NUM_SEQS": "4",
        "COMMON_SPEC_TOKENS": "6",
        "P_CAPTURE_MODE": "NONE",
        "P_PREFILL_CAPTURE_TOKENS": "4096,8192",
        "COMMON_SERVED_NAME": "m",
        "DRAFT": "/models/draft",
        "SPEC_METHOD": "dflash",
    }
    proc = _bash("prefill.sh", env)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert out.startswith("vllm serve /models/m ")
    assert "--port 8100" in out
    assert "--served-model-name m" in out
    assert "--compilation-config" in out
    assert "cudagraph_mode" in out and "NONE" in out
    assert "--speculative-config" in out
    assert "method" in out and "dflash" in out and "/models/draft" in out
    assert "8100" in out


def test_prefill_dry_run_extra_pip_packages_dry_run():
    env = {
        "HOME": "/tmp",
        "DRY_RUN": "1",
        "HOST_ID": "h",
        "BIND_IP": "127.0.0.1",
        "NIC": "eth0",
        "MODEL": "/models/m",
        "P_PORT": "8100",
        "P_NPUS": "0",
        "P_MAX_NUM_SEQS": "2",
        "P_SPEC_TOKENS": "0",
        "P_CAPTURE_MODE": "NONE",
        "P_EXTRA_PIP_PACKAGES": "xlite==1",
    }
    proc = _bash("prefill.sh", env)
    assert proc.returncode == 0, proc.stderr
    assert "DRY_RUN: would install: xlite==1" in proc.stderr


def test_decode_and_single_dry_run_speculative_branches():
    base = {
        "HOME": "/tmp",
        "DRY_RUN": "1",
        "HOST_ID": "h",
        "BIND_IP": "127.0.0.1",
        "NIC": "eth0",
        "MODEL": "/models/m",
        "D_PORT": "8200",
        "D_NPUS": "0",
        "D_MAX_NUM_SEQS": "2",
        "D_SPEC_TOKENS": "0",
        "D_CAPTURE_MODE": "NONE",
    }
    proc = _bash("decode.sh", base)
    assert proc.returncode == 0, proc.stderr
    assert "--speculative-config" not in proc.stdout
    assert "--compilation-config" in proc.stdout

    single_base = {
        "HOME": "/tmp",
        "DRY_RUN": "1",
        "HOST_ID": "h",
        "BIND_IP": "127.0.0.1",
        "NIC": "eth0",
        "MODEL": "/models/m",
        "S_PORT": "8300",
        "S_NPUS": "0,1",
        "S_MAX_NUM_SEQS": "2",
        "S_SPEC_TOKENS": "4",
        "S_CAPTURE_MODE": "NONE",
    }
    # 内置 MTP
    proc_mtp = _bash("single.sh", single_base)
    assert proc_mtp.returncode == 0, proc_mtp.stderr
    assert "qwen3_5_mtp" in proc_mtp.stdout
    assert "num_speculative_tokens" in proc_mtp.stdout

    # DRAFT 为空且 SPEC_METHOD=dflash* -> 明确报错
    proc_err = _bash("single.sh", {**single_base, "S_SPEC_METHOD": "dflash2"})
    assert proc_err.returncode == 1
    assert "需要 DRAFT" in proc_err.stderr

    # DRAFT 非空
    proc_draft = _bash(
        "single.sh",
        {**single_base, "DRAFT": "/models/draft", "S_SPEC_METHOD": "dflash"},
    )
    assert proc_draft.returncode == 0, proc_draft.stderr
    assert "dflash" in proc_draft.stdout and "/models/draft" in proc_draft.stdout


def test_single_dry_run_uses_prefill_capture_tokens():
    env = {
        "HOME": "/tmp",
        "DRY_RUN": "1",
        "HOST_ID": "h",
        "BIND_IP": "127.0.0.1",
        "NIC": "eth0",
        "MODEL": "/models/m",
        "S_PORT": "8300",
        "S_NPUS": "0,1",
        "S_MAX_NUM_SEQS": "4",
        "S_SPEC_TOKENS": "6",
        "S_SPEC_METHOD": "qwen3_5_mtp",
        "S_CAPTURE_MODE": "PIECEWISE",
        "S_PREFILL_CAPTURE_TOKENS": "8192，4096",
        "COMMON_PREFILL_CAPTURE_TOKENS": "1024",
    }
    proc = _bash("single.sh", env)
    assert proc.returncode == 0, proc.stderr
    argv = shlex.split(proc.stdout)
    config = json.loads(argv[argv.index("--compilation-config") + 1])
    assert config["cudagraph_mode"] == "PIECEWISE"
    assert config["prefill_cudagraph_capture_token_sizes"] == [4096, 8192]

    proc_invalid = _bash("single.sh", {**env, "S_PREFILL_CAPTURE_TOKENS": "0,4096"})
    assert "PREFILL_CAPTURE_TOKENS 非法" in proc_invalid.stderr


def test_invalid_prefill_capture_tokens_fails():
    env = {
        "HOME": "/tmp",
        "DRY_RUN": "1",
        "HOST_ID": "h",
        "BIND_IP": "127.0.0.1",
        "NIC": "eth0",
        "MODEL": "/models/m",
        "P_PORT": "8100",
        "P_NPUS": "0",
        "P_MAX_NUM_SEQS": "2",
        "P_SPEC_TOKENS": "0",
        "P_CAPTURE_MODE": "PIECEWISE",
        "P_PREFILL_CAPTURE_TOKENS": "0,4096",
    }
    proc = _bash("prefill.sh", env)
    assert "P_PREFILL_CAPTURE_TOKENS 非法" in proc.stderr


def test_prefill_decode_native_mtp_config_matches_single():
    base = {
        "HOME": "/tmp",
        "DRY_RUN": "1",
        "HOST_ID": "h",
        "BIND_IP": "127.0.0.1",
        "NIC": "eth0",
        "MODEL": "/models/m",
        "P_PORT": "8100",
        "P_NPUS": "0,1",
        "P_MAX_NUM_SEQS": "4",
        "D_PORT": "8200",
        "D_NPUS": "0,1",
        "D_MAX_NUM_SEQS": "4",
        "SPEC_TOKENS": "3",
        "SPEC_METHOD": "qwen3_5_mtp",
        "SPEC_ENFORCE_EAGER": "false",
        "SPEC_INDEX_SHARE": "true",
        "P_CAPTURE_MODE": "NONE",
        "D_CAPTURE_MODE": "FULL_DECODE_ONLY",
    }
    for script, port_key in (("prefill.sh", "P_PORT"), ("decode.sh", "D_PORT")):
        proc = _bash(script, {**base, port_key: "8100" if "P" == port_key[0] else "8200"})
        assert proc.returncode == 0, proc.stderr
        argv = shlex.split(proc.stdout)
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        assert spec == {
            "method": "qwen3_5_mtp",
            "num_speculative_tokens": 3,
            "enforce_eager": False,
            "index_share_for_mtp_iteration": True,
        }

    # DRAFT 为空且 SPEC_METHOD=dflash* -> 报错
    for script in ("prefill.sh", "decode.sh"):
        proc_err = _bash(script, {**base, "SPEC_METHOD": "dflash2"})
        assert proc_err.returncode == 1
        assert "需要 DRAFT" in proc_err.stderr

    # DRAFT 非空仍走外部 draft 分支
    for script in ("prefill.sh", "decode.sh"):
        proc_draft = _bash(
            script,
            {**base, "DRAFT": "/models/draft", "SPEC_METHOD": "dflash"},
        )
        assert proc_draft.returncode == 0, proc_draft.stderr
        argv = shlex.split(proc_draft.stdout)
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        assert spec["method"] == "dflash"
        assert spec["model"] == "/models/draft"

    # single 也接受 SPEC_INDEX_SHARE 前缀覆盖
    single_env = {
        "HOME": "/tmp",
        "DRY_RUN": "1",
        "HOST_ID": "h",
        "BIND_IP": "127.0.0.1",
        "NIC": "eth0",
        "MODEL": "/models/m",
        "S_PORT": "8300",
        "S_NPUS": "0,1",
        "S_MAX_NUM_SEQS": "4",
        "S_SPEC_TOKENS": "3",
        "S_SPEC_METHOD": "qwen3_5_mtp",
        "S_SPEC_INDEX_SHARE": "true",
        "S_CAPTURE_MODE": "FULL_DECODE_ONLY",
    }
    proc_single = _bash("single.sh", single_env)
    assert proc_single.returncode == 0, proc_single.stderr
    argv = shlex.split(proc_single.stdout)
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert spec["index_share_for_mtp_iteration"] is True
