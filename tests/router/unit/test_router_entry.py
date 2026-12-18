"""router_entry 参数解析、拓扑选择与启动分支单元测试。"""
from __future__ import annotations

import asyncio

import pytest

from shim import router_entry


def test_parse_args_defaults_and_env_precedence():
    args = router_entry.parse_args([], env={})
    assert args.mode == "pd"
    assert args.host == "0.0.0.0"
    assert args.port == 8080
    assert args.prefiller_port == 8100
    assert args.decoder_port == 8200
    assert args.single_port == 8300

    args2 = router_entry.parse_args(
        ["--port", "9000", "--log-level", "DEBUG"],
        env={
            "ROUTER_MODE": "single",
            "STACK_MODE": "pd",
            "BIND_IP": "10.0.0.1",
            "ROUTER_PORT": "8888",
            "P_PORT": "1",
            "D_PORT": "2",
            "S_PORT": "3",
        },
    )
    assert args2.mode == "single"
    assert args2.host == "10.0.0.1"
    assert args2.port == 9000
    assert args2.prefiller_port == 1
    assert args2.decoder_port == 2
    assert args2.single_port == 3
    assert args2.log_level == "DEBUG"

    args3 = router_entry.parse_args([], env={"STACK_MODE": "single", "GATEWAY_HOST": "127.0.0.1"})
    assert args3.mode == "single"
    assert args3.host == "127.0.0.1"


def test_env_int_error_is_valueerror_and_args_surface_systemexit():
    with pytest.raises(ValueError):
        router_entry._env_int("P_PORT", 8100, {"P_PORT": "bad"})
    with pytest.raises(SystemExit) as exc:
        router_entry.parse_args([], env={"P_PORT": "bad"})
    assert "P_PORT" in str(exc.value)


def test_normalize_mode_and_resolve_impl_aliases():
    assert router_entry.normalize_mode(" PD ") == "pd"
    assert router_entry.normalize_mode("single") == "single"
    with pytest.raises(ValueError):
        router_entry.normalize_mode("other")

    assert router_entry.resolve_impl("single", {"ROUTER_IMPL": "layerwise"}) == "single"
    for alias in ("", "pd", "pfirst", "p-first", "PD"):
        assert router_entry.resolve_impl("pd", {"ROUTER_IMPL": alias}) == "pd"
    for alias in ("layerwise", "d-first", "dfirst", "LAYERWISE"):
        assert router_entry.resolve_impl("pd", {"ROUTER_IMPL": alias}) == "layerwise"
    with pytest.raises(ValueError):
        router_entry.resolve_impl("pd", {"ROUTER_IMPL": "unknown"})


def test_build_config_and_layerwise_argv():
    args = router_entry.parse_args(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "8081",
            "--max-retries",
            "5",
            "--retry-delay",
            "0.2",
            "--prefill-retry-delay",
            "0.3",
            "--backend-check-interval",
            "9",
            "--log-level",
            "WARNING",
            "--prefiller-port",
            "111",
            "--decoder-port",
            "222",
        ],
        env={},
    )
    cfg = router_entry.build_config(args, {"PD_MAX_INFLIGHT": "7", "PD_RESET_TOKEN": "r"})
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8081
    assert cfg.max_retries == 5
    assert cfg.retry_delay == 0.2
    assert cfg.prefill_retry_delay == 0.3
    assert cfg.backend_check_interval == 9.0
    assert cfg.log_level == "WARNING"
    assert cfg.max_inflight == 7
    assert cfg.reset_token == "r"
    argv = router_entry.layerwise_argv(args)
    assert argv[:4] == ["--host", "127.0.0.1", "--port", "8081"]
    assert "--prefiller-ports" in argv and "111" in argv
    assert "--decoder-ports" in argv and "222" in argv
    assert "--max-retries" in argv and "5" in argv
    assert "--retry-delay" in argv and "0.2" in argv


def test_create_topology_returns_expected_topology_without_network():
    async def run():
        args_single = router_entry.parse_args(["--mode", "single", "--single-port", "9300"], env={})
        cfg = router_entry.build_config(args_single, {})
        topo = router_entry.create_topology(args_single, "single", cfg)
        assert topo.name == "single"
        assert topo.backend.port == 9300
        await topo.close()

        args_pd = router_entry.parse_args(
            ["--prefiller-port", "9100", "--decoder-port", "9200"], env={}
        )
        cfg2 = router_entry.build_config(args_pd, {})
        topo2 = router_entry.create_topology(args_pd, "pd", cfg2)
        assert topo2.name == "pd"
        assert topo2.prefiller == ("0.0.0.0", 9100)
        assert topo2.decoder == ("0.0.0.0", 9200)
        await topo2.close()
        with pytest.raises(ValueError):
            router_entry.create_topology(args_pd, "layerwise", cfg2)

    asyncio.run(run())


def test_main_selection_and_layerwise_exec(monkeypatch):
    import gateway.app as gateway_app

    calls = []
    sentinel = object()
    monkeypatch.setattr(router_entry, "create_topology", lambda args, impl, cfg: sentinel)
    monkeypatch.setattr(
        gateway_app, "main", lambda topology, cfg: calls.append((topology, cfg))
    )

    router_entry.main(["--mode", "single", "--single-port", "9999"], env={"PD_MAX_INFLIGHT": "3"})
    assert calls and calls[-1][0] is sentinel
    assert calls[-1][1].port == 8080
    assert calls[-1][1].max_inflight == 3

    router_entry.main(["--mode", "pd"], env={"ROUTER_IMPL": "pd"})
    assert len(calls) == 2

    with pytest.raises(SystemExit):
        router_entry.main(["--mode", "pd"], env={"ROUTER_IMPL": "invalid"})

    exec_calls = []
    monkeypatch.setattr(
        router_entry.os,
        "execv",
        lambda exe, argv: exec_calls.append((exe, argv)),
    )
    calls.clear()
    router_entry.main(
        ["--mode", "pd", "--port", "8082", "--prefiller-port", "8101"],
        env={"ROUTER_IMPL": "dfirst"},
    )
    assert not calls
    assert len(exec_calls) == 1
    exe, argv = exec_calls[0]
    assert exe == router_entry.sys.executable
    assert argv[1] == router_entry.LAYERWISE_PROXY
    assert "--port" in argv and "8082" in argv
    assert "8101" in argv
