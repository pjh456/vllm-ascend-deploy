"""Gateway/topology construction helpers shared by integration tests."""
from __future__ import annotations

from gateway import config
from gateway.app import Gateway
from gateway.topologies.pd import PDTopology
from gateway.topologies.single import SingleTopology

from .backends import DummyClient


def make_cfg(**overrides) -> config.GatewayConfig:
    values = dict(host="127.0.0.1", port=8080, max_retries=1, retry_delay=0.0)
    values.update(overrides)
    return config.GatewayConfig(**values)


def make_pd_gateway() -> tuple[Gateway, PDTopology]:
    cfg = make_cfg()
    topology = PDTopology(
        cfg,
        "127.0.0.1",
        1,
        "127.0.0.1",
        2,
        prefill_client=DummyClient(),
        decode_client=DummyClient(),
    )
    topology.monitor.set_ready("prefill", True)
    topology.monitor.set_ready("decode", True)
    return Gateway(topology, cfg), topology


def make_single_gateway(**cfg_overrides) -> tuple[Gateway, SingleTopology]:
    cfg = make_cfg(**cfg_overrides)
    topology = SingleTopology(cfg, "127.0.0.1", 3, client=DummyClient())
    topology.monitor.set_ready("single", True)
    return Gateway(topology, cfg), topology
