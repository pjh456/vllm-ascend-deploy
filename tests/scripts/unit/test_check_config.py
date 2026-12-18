"""deploycheck.config 纯解析函数单元测试。"""
from __future__ import annotations

from scripts.deploycheck import config


def test_parse_size_variants():
    assert config.parse_size("") is None
    assert config.parse_size("bad") is None
    assert config.parse_size("1024") == 1024
    assert config.parse_size("1k") == 1024
    assert config.parse_size("1.5m") == int(1.5 * 1024 * 1024)
    assert config.parse_size("384g") == 384 * 1024**3
    assert config.parse_size("2t") == 2 * 1024**4
    assert config.parse_size("64GB") == 64 * 1024**3


def test_applicable_by_mode():
    assert config.applicable("STACK_MODE", "pd") is False
    assert config.applicable("P_PORT", "pd") is True
    assert config.applicable("S_PORT", "pd") is False
    assert config.applicable("S_PORT", "single") is True
    assert config.applicable("P_PORT", "single") is False
    assert config.applicable("D_NPUS", "single") is False
    assert config.applicable("KV_CONNECTOR", "single") is False
    assert config.applicable("KV_CONNECTOR", "pd") is True
    assert config.applicable("MODEL", "single") is True


def test_effective_env_precedence_and_truthiness():
    real = {"P_MAX_NUM_SEQS": "8", "COMMON_MAX_NUM_SEQS": "16", "MAX_NUM_SEQS": "32"}
    assert config.effective_env(real, "P", "MAX_NUM_SEQS") == "8"
    real2 = {"P_MAX_NUM_SEQS": "", "COMMON_MAX_NUM_SEQS": "16", "MAX_NUM_SEQS": "32"}
    assert config.effective_env(real2, "P", "MAX_NUM_SEQS") == "16"
    real3 = {"MAX_NUM_SEQS": "32"}
    assert config.effective_env(real3, "D", "MAX_NUM_SEQS") == "32"
    assert config.effective_env({}, "D", "MAX_NUM_SEQS") == ""


def test_parse_env_file_and_text(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "# comment\nA=1\nB = 'two'\nC=\"three\"\nno_equal\n\n",
        encoding="utf-8",
    )
    assert config.parse_env(str(path)) == {"A": "1", "B": "two", "C": "three"}
    assert config.parse_env_text("A=1\n# x\nB= 2 \n") == {"A": "1", "B": "2"}


def test_localize_and_config_paths():
    assert config.localize("@/opt/vllm/hosts/h/a.json", root="/repo") == "/repo/hosts/h/a.json"
    assert config.localize("/opt/vllm/x", root="/repo") == "/repo/x"
    assert config.localize("/tmp/x", root="/repo") == "/tmp/x"
    assert config.config_paths("P_ADDITIONAL_CONFIG", "@/opt/vllm/a.json,@/opt/vllm/b.json") == [
        "/opt/vllm/a.json",
        "/opt/vllm/b.json",
    ]
    assert config.config_paths("P_KV_TRANSFER_CONFIG", "@/opt/vllm/kv.json") == ["/opt/vllm/kv.json"]
    assert config.config_paths("OTHER", "@/opt/vllm/a.json,@b") == ["/opt/vllm/a.json,@b"]
    assert config.config_paths("OTHER", "plain") == []


def test_kv_children_single_and_multi(tmp_path):
    single = {"kv_connector": "MooncakeConnectorV2", "kv_connector_extra_config": {"use_layerwise": False}}
    assert "MooncakeConnectorV2" in config.kv_children_data(single)

    multi = {
        "kv_connector": "MultiConnector",
        "kv_connector_extra_config": {
            "connectors": [
                {"kv_connector": "MooncakeConnectorV2", "x": 1},
                {"kv_connector": "PreemptOffloadConnector", "y": 2},
                {"no_name": True},
            ]
        },
    }
    children = config.kv_children_data(multi)
    assert set(children) == {"MooncakeConnectorV2", "PreemptOffloadConnector"}
    assert config.kv_children_data({}) == {}
    assert config.kv_children_data({"kv_connector_extra_config": {"connectors": "bad"}}) == {}

    path = tmp_path / "kv.json"
    path.write_text('{"kv_connector":"Single","a":1}', encoding="utf-8")
    assert "Single" in config.kv_children(str(path))
    assert config.kv_children(str(tmp_path / "missing.json")) == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{bad", encoding="utf-8")
    assert config.kv_children(str(bad)) == {}
    assert config.kv_children(str(path), lambda p: "") == {}
    assert "Single" in config.kv_children("unused", lambda p: path.read_text())
