"""deploycheck.rules 纯配置规则单元测试。"""
from __future__ import annotations

import json

from scripts.deploycheck import rules
from scripts.deploycheck.host import Host


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


def _host(tmp_path):
    return Host(root=str(tmp_path))


def _base_env(**overrides):
    values = {
        "STACK_MODE": "pd",
        "ROUTER_IMPL": "pd",
        "P_PORT": "8100",
        "D_PORT": "8200",
        "ROUTER_PORT": "8080",
        "METRICS_PORT": "29000",
        "MODEL_ROOT": "/models",
        "MODEL": "/models/m",
        "DRAFT": "",
        "COMMON_TP": "4",
        "COMMON_SERVED_NAME": "m",
        "KV_BOOTSTRAP_PORT": "28000",
        "P_CAPTURE_MODE": "NONE",
        "D_CAPTURE_MODE": "FULL_DECODE_ONLY",
        "P_MAX_NUM_SEQS": "4",
        "P_SPEC_TOKENS": "6",
        "D_MAX_NUM_SEQS": "4",
        "D_SPEC_TOKENS": "6",
        "MMC_SHM_SIZE": "820g",
    }
    values.update(overrides)
    return values


def test_normalize_mode_and_required_env():
    mode, errors = rules.normalize_mode({"STACK_MODE": "bad"})
    assert mode == "pd" and errors and "STACK_MODE" in errors[0]
    mode2, errors2 = rules.normalize_mode({"STACK_MODE": "single"})
    assert mode2 == "single" and errors2 == []

    tmpl = {"MODEL": "__X__", "NEW_KEY": "y", "P_PORT": "1", "S_PORT": "2", "STACK_MODE": "pd"}
    real = {"STACK_MODE": "pd", "MODEL": "__Y__", "S_PORT": "2"}
    errors = rules.check_required_env(real, tmpl, "single")
    assert any("缺少键" in e and "NEW_KEY" in e for e in errors)
    assert any("仍有占位符" in e and "MODEL" in e for e in errors)
    assert not any("S_PORT" in e for e in errors)


def test_runtime_env_checks():
    assert rules.check_runtime_env({}, {"A": "1"}, rt_present=False, rt_tmpl_present=False) == []
    errs = rules.check_runtime_env({}, {"A": "1"}, rt_present=False, rt_tmpl_present=True)
    assert "缺少 runtime.env" in errs[0]
    errs2 = rules.check_runtime_env({"A": "1"}, {"A": "1", "B": "2"}, rt_present=True, rt_tmpl_present=True)
    assert "B" in errs2[0]


def test_check_ports_both_modes():
    assert rules.check_ports(_base_env(), "pd") == []
    errors = rules.check_ports(_base_env(P_PORT="", D_PORT="8200", ROUTER_PORT="8080", METRICS_PORT="29000"), "pd")
    assert "端口未设置" in errors[0] and "P_PORT" in errors[0]
    errors2 = rules.check_ports(_base_env(P_PORT="8080"), "pd")
    assert "端口重复" in errors2[0]
    assert rules.check_ports(_base_env(S_PORT="8300"), "single") == []
    errors3 = rules.check_ports(_base_env(S_PORT="8080"), "single")
    assert "端口重复" in errors3[0]


def test_model_path_containment():
    assert rules.model_path_containment_errors(_base_env()) == []
    errors = rules.model_path_containment_errors(_base_env(MODEL="/other/m", DRAFT="/models/d"))
    assert len(errors) == 1 and "MODEL" in errors[0]


def test_check_config_references_json_and_required_json(tmp_path):
    def env_path(rel):
        return f"@/opt/vllm/{rel}"

    root = tmp_path / "repo"
    _write(root / "hosts/h/a.json", '{"a": 1}')
    _write(root / "hosts/h/bad.json", "{bad")
    _write(root / "hosts/h/p.json", "__PLACEHOLDER__")
    host = Host(root=str(root))
    real = {
        "P_ADDITIONAL_CONFIG": env_path("hosts/h/a.json"),
        "P_KV_TRANSFER_CONFIG": env_path("hosts/h/missing.json"),
        "D_ADDITIONAL_CONFIG": env_path("hosts/h/bad.json"),
        "S_ADDITIONAL_CONFIG": env_path("hosts/h/a.json"),
    }
    errors = rules.check_config_references(real, "pd", str(root / "hosts/h"), root=str(root), fs=host)
    assert any("missing.json" in e for e in errors)
    assert any("bad.json" in e and "JSON 非法" in e for e in errors)
    # single 模式忽略 P_/D_ 键
    errors_single = rules.check_config_references(real, "single", str(root / "hosts/h"), root=str(root), fs=host)
    assert errors_single == []

    required = {"a.json", "p.json"}
    errs2 = rules.check_required_json(str(root / "hosts/h"), required, host)
    assert any("p.json 仍有占位符" in e for e in errs2)
    _write(root / "hosts/h/bad2.json", "{")
    errs3 = rules.check_required_json(str(root / "hosts/h"), {"bad2.json", "missing.json"}, host)
    assert any("缺少 missing.json" in e for e in errs3)
    assert any("不是合法 JSON" in e for e in errs3)


def test_capture_keys_and_summary():
    assert rules.check_capture_keys(_base_env(), "pd") == []
    errs = rules.check_capture_keys(_base_env(P_CAPTURE_MODE=""), "pd")
    assert "P_CAPTURE_MODE 未设置" in errs[0]
    assert rules.check_capture_keys(_base_env(S_CAPTURE_MODE="NONE"), "single") == []

    summary, warnings = rules.capture_summary(
        _base_env(P_CAPTURE_MODE="NONE", D_CAPTURE_MODE="FULL_DECODE_ONLY"),
        "pd",
    )
    assert "P=eager" in summary[0]
    assert "D=decode request 1..4" in summary[0]
    assert warnings == []

    summary2, warnings2 = rules.capture_summary(
        _base_env(P_CAPTURE_MODE="FULL", P_PREFILL_CAPTURE_TOKENS="4096,8192"),
        "pd",
    )
    assert "prefill token [4096,8192]（2 档）" in summary2[0]
    assert warnings2 == []

    summary3, warnings3 = rules.capture_summary(
        _base_env(P_CAPTURE_MODE="PIECEWISE"), "pd"
    )
    assert warnings3 and "PREFILL_CAPTURE_TOKENS" in warnings3[0]
    assert "7..28" in summary3[0]


def test_kv_p_and_router_compat_rules(tmp_path):
    conf = tmp_path / "conf"
    kvp = {
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_port": "28000",
                    "kv_connector_extra_config": {
                        "prefill": {"tp_size": 4},
                        "decode": {"tp_size": 4},
                        "use_layerwise": False,
                    },
                }
            ]
        }
    }
    _write(conf / "kv-p.json", json.dumps(kvp))
    _write(conf / "kv-d.json", json.dumps(kvp))
    host = Host(root=str(tmp_path))
    real = _base_env()
    assert rules.check_kv_p(real, "pd", str(conf), 4, host) == []
    assert any("tp_size" in e for e in rules.check_kv_p(real, "pd", str(conf), 8, host))
    assert any("kv_port" in e for e in rules.check_kv_p(_base_env(KV_BOOTSTRAP_PORT="28001"), "pd", str(conf), 4, host))
    _write(conf / "kv-p.json", '{"kv_connector_extra_config":{"connectors":[{}]}}')
    assert any("结构异常" in e for e in rules.check_kv_p(real, "pd", str(conf), 4, host))

    assert rules.check_router_kv_compat(real, "pd", str(conf), root=str(tmp_path), fs=host) == []
    # layerwise 需要 use_layerwise=true 且 proxy 存在
    layerwise_real = _base_env(ROUTER_IMPL="layerwise")
    errs = rules.check_router_kv_compat(layerwise_real, "pd", str(conf), root=str(tmp_path), fs=host)
    assert any("use_layerwise=true" in e for e in errs)
    assert any("缺少 shim/load_balance_proxy" in e for e in errs)
    # push layerwise 但 impl=pd
    _write(conf / "kv-p.json", json.dumps(kvp).replace('"use_layerwise": false', '"use_layerwise": true'))
    _write(conf / "kv-d.json", json.dumps(kvp).replace('"use_layerwise": false', '"use_layerwise": true'))
    errs2 = rules.check_router_kv_compat(real, "pd", str(conf), root=str(tmp_path), fs=host)
    assert any("需要 ROUTER_IMPL=layerwise" in e for e in errs2)
    # AscendStore layerwise 需要 layerwise proxy 与 push
    store_kvp = json.loads(json.dumps(kvp))
    store_kvp["kv_connector_extra_config"]["connectors"].append(
        {"kv_connector": "AscendStoreConnector", "kv_connector_extra_config": {"use_layerwise": True}}
    )
    _write(conf / "kv-p.json", json.dumps(store_kvp))
    _write(conf / "kv-d.json", json.dumps(store_kvp))
    errs3 = rules.check_router_kv_compat(_base_env(ROUTER_IMPL="bogus"), "pd", str(conf), root=str(tmp_path), fs=host)
    assert any("ROUTER_IMPL 只能是" in e for e in errs3)


def test_mmc_single_and_preempt_rules(tmp_path):
    conf = tmp_path / "conf"
    host = Host(root=str(tmp_path))
    real = _base_env()
    _write(conf / "mmc-local.conf", "ock.mmc.local_service.world_size = 8\n")
    assert rules.check_mmc_local(real, "pd", str(conf), 4, host) == []
    _write(conf / "mmc-local.conf", "ock.mmc.local_service.world_size = 4\n")
    assert any("小于 TP*2=8" in e for e in rules.check_mmc_local(real, "pd", str(conf), 4, host))
    _write(conf / "mmc-local.conf", "no world size\n")
    assert any("缺少 world_size" in e for e in rules.check_mmc_local(real, "pd", str(conf), 4, host))

    single_real = _base_env(STACK_MODE="single", S_KV_TRANSFER_CONFIG="@/opt/vllm/hosts/h/kv-single.json")
    kv_single = {"kv_connector": "AscendStoreConnector", "kv_role": "kv_both"}
    _write(tmp_path / "hosts/h/kv-single.json", json.dumps(kv_single))
    _write(conf / "mmc-local.conf", "ock.mmc.local_service.world_size = 4\n")
    _write(conf / "mmc-meta.conf", "")
    assert rules.check_single_kv(single_real, "single", str(conf), str(tmp_path), 4, host) == []
    kv_bad = {"kv_connector": "Other", "kv_role": "kv_both"}
    _write(tmp_path / "hosts/h/kv-single.json", json.dumps(kv_bad))
    assert any("kv-single.json" in e for e in rules.check_single_kv(single_real, "single", str(conf), str(tmp_path), 4, host))
    _write(conf / "mmc-local.conf", "ock.mmc.local_service.world_size = 2\n")
    assert any("小于 TP=4" in e for e in rules.check_single_kv(single_real, "single", str(conf), str(tmp_path), 4, host))

    assert rules.check_single_host_yaml("pd", str(conf), host) == []
    assert any("缺少 host.yaml" in e for e in rules.check_single_host_yaml("single", str(conf), host))
    _write(conf / "host.yaml", "services:\n  prefill:\n    devices: []\n")
    assert any("single 服务" in e for e in rules.check_single_host_yaml("single", str(conf), host))
    _write(conf / "host.yaml", "services:\n  single:\n    devices: []\n")
    assert rules.check_single_host_yaml("single", str(conf), host) == []

    kvp = {
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "PreemptOffloadConnector",
                    "kv_connector_extra_config": {"cpu_bytes_to_use_per_rank": 68719476736},
                }
            ]
        }
    }
    _write(conf / "kv-p.json", json.dumps(kvp))
    _write(conf / "kv-d.json", json.dumps(kvp))
    assert rules.check_preempt_offload(real, "pd", str(conf), 4, host) == []
    errors = rules.check_preempt_offload(_base_env(MMC_SHM_SIZE="100g"), "pd", str(conf), 4, host)
    assert len(errors) == 2 and "PreemptOffload" in errors[0]
