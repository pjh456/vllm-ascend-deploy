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


def _qwen4_model_config(tmp_path):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    layer_types = [
        "full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)
    ]
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "layer_types": layer_types,
                    "head_dim": 256,
                    "num_key_value_heads": 2,
                    "mtp_num_hidden_layers": 1,
                    "mtp": {"layer_types": ["full_attention"]},
                },
            }
        ),
        encoding="utf-8",
    )
    return str(model)


def _hisparse_env(tmp_path, **overrides):
    real = _base_env(
        MODEL=_qwen4_model_config(tmp_path),
        COMMON_MAX_MODEL_LEN="307200",
        COMMON_BLOCK_SIZE="512",
        SPEC_TOKENS="3",
        DATTENTION="x",
    )
    real.pop("DATTENTION")
    real.update(
        {
            "D_ATTENTION_CONFIG": "@/opt/vllm/hosts/h/attention-d.json",
            "P_ATTENTION_CONFIG": "",
            "P_KV_TRANSFER_CONFIG": "@/opt/vllm/hosts/h/kv-p.json",
            "D_KV_TRANSFER_CONFIG": "@/opt/vllm/hosts/h/kv-d.json",
        }
    )
    real.update(overrides)
    return real


def _hisparse_kv_files(tmp_path, *, host_pool_gib=4, order="his", layerwise=False):
    conf = tmp_path / "conf"
    _write(
        tmp_path / "hosts/h/attention-d.json",
        json.dumps({"hisparse_config": {"eager_host_mirror": True}}),
    )
    mc_p = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": "28000",
        "kv_connector_extra_config": {
            "transfer_backend": "memfabric",
            "use_layerwise": False,
            "memfabric_transfer_protocol": "sdma",
            "prefill": {"tp_size": 4},
            "decode": {"tp_size": 4},
        },
    }
    mc_d = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": "28100",
        "kv_connector_extra_config": {
            "transfer_backend": "memfabric",
            "use_layerwise": layerwise,
            "memfabric_transfer_protocol": "sdma",
            "prefill": {"tp_size": 4},
            "decode": {"tp_size": 4},
        },
    }
    his = {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {"host_pool_gib": host_pool_gib},
    }
    kvp = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "engine_id": "0",
        "kv_connector_extra_config": {"connectors": [mc_p]},
    }
    kvd = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "engine_id": "1",
        "kv_connector_extra_config": {
            "connectors": [his, mc_d] if order == "his" else [mc_d, his]
        },
    }
    _write(conf / "kv-p.json", json.dumps(kvp))
    _write(conf / "kv-d.json", json.dumps(kvd))
    return conf, kvp, kvd


def test_pd_hisparse_valid_and_host_pool_lower_bound(tmp_path):
    conf, _, _ = _hisparse_kv_files(tmp_path, host_pool_gib=4)
    real = _hisparse_env(tmp_path)
    host = Host(root=str(tmp_path))
    errs = rules.check_pd_hisparse(
        real, "pd", str(conf), root=str(tmp_path), tp=4, fs=host
    )
    assert errs == []
    # 307200 @ block512 + MTP3 的 planner 下限约 2.08 GiB/rank
    conf2, _, _ = _hisparse_kv_files(tmp_path / "low", host_pool_gib=2)
    host2 = Host(root=str(tmp_path / "low"))
    real2 = _hisparse_env(tmp_path / "low")
    errs2 = rules.check_pd_hisparse(
        real2, "pd", str(conf2), root=str(tmp_path / "low"), tp=4, fs=host2
    )
    assert any("host_pool_gib=2 低于启动下限" in e for e in errs2)


def test_pd_hisparse_rejects_order_attention_roles_and_bad_keys(tmp_path):
    # HiSparse 顺序错误
    conf, _, _ = _hisparse_kv_files(tmp_path / "order", order="moon")
    real = _hisparse_env(tmp_path / "order")
    host = Host(root=str(tmp_path / "order"))
    errs = rules.check_pd_hisparse(
        real, "pd", str(conf), root=str(tmp_path / "order"), tp=4, fs=host
    )
    assert any("HiSparseConnector 必须排在 MooncakeConnectorV2 之前" in e for e in errs)

    # D_ATTENTION_CONFIG 缺失 / P 侧启用 hisparse
    conf, _, _ = _hisparse_kv_files(tmp_path / "att")
    host = Host(root=str(tmp_path / "att"))
    real = _hisparse_env(tmp_path / "att", D_ATTENTION_CONFIG="")
    errs = rules.check_pd_hisparse(
        real, "pd", str(conf), root=str(tmp_path / "att"), tp=4, fs=host
    )
    assert any("必须设置 D_ATTENTION_CONFIG" in e for e in errs)

    p_att = tmp_path / "att/hosts/h/p-att.json"
    _write(p_att, json.dumps({"hisparse_config": {"eager_host_mirror": True}}))
    real = _hisparse_env(
        tmp_path / "att", P_ATTENTION_CONFIG="@/opt/vllm/hosts/h/p-att.json"
    )
    errs = rules.check_pd_hisparse(
        real, "pd", str(conf), root=str(tmp_path / "att"), tp=4, fs=host
    )
    assert any("P_ATTENTION_CONFIG" in e and "不应启用" in e for e in errs)

    # 非法键 / 非法协议 / layerwise / P 有 HiSparse
    conf, kvp, kvd = _hisparse_kv_files(tmp_path / "key")
    kvd["kv_connector_extra_config"]["connectors"][1]["kv_connector_extra_config"][
        "memfabric_host_staging"
    ] = True
    kvd["kv_connector_extra_config"]["connectors"][1]["kv_connector_extra_config"][
        "memfabric_transfer_protocol"
    ] = "host_tcp"
    kvp["kv_connector_extra_config"]["connectors"].append(
        {"kv_connector": "HiSparseConnector", "kv_role": "kv_producer"}
    )
    _write(conf / "kv-p.json", json.dumps(kvp))
    _write(conf / "kv-d.json", json.dumps(kvd))
    host = Host(root=str(tmp_path / "key"))
    real = _hisparse_env(tmp_path / "key")
    errs = rules.check_pd_hisparse(
        real, "pd", str(conf), root=str(tmp_path / "key"), tp=4, fs=host
    )
    assert any("memfabric_host_staging" in e for e in errs)
    assert any("memfabric_transfer_protocol" in e for e in errs)
    assert any("kv-p.json（producer）不应包含 HiSparseConnector" in e for e in errs)

    conf, _, _ = _hisparse_kv_files(tmp_path / "lw", layerwise=True)
    host = Host(root=str(tmp_path / "lw"))
    real = _hisparse_env(tmp_path / "lw")
    errs = rules.check_pd_hisparse(
        real, "pd", str(conf), root=str(tmp_path / "lw"), tp=4, fs=host
    )
    assert any("use_layerwise=false" in e for e in errs)


def test_pd_hisparse_accepts_inline_attention_and_skips_non_hisparse(tmp_path):
    conf, _, _ = _hisparse_kv_files(tmp_path / "inline")
    real = _hisparse_env(
        tmp_path / "inline",
        D_ATTENTION_CONFIG=json.dumps({"hisparse_config": {"eager_host_mirror": True}}),
    )
    host = Host(root=str(tmp_path / "inline"))
    assert rules.check_pd_hisparse(
        real, "pd", str(conf), root=str(tmp_path / "inline"), tp=4, fs=host
    ) == []

    conf_plain = tmp_path / "plain/conf"
    kvd = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                }
            ]
        },
    }
    _write(conf_plain / "kv-d.json", json.dumps(kvd))
    host_plain = Host(root=str(tmp_path / "plain"))
    real_plain = _base_env(MODEL=str(tmp_path / "plain/model"))
    assert rules.check_pd_hisparse(
        real_plain, "pd", str(conf_plain), root=str(tmp_path / "plain"), tp=4, fs=host_plain
    ) == []
