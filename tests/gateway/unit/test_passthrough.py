"""透传路由决策单元测试。"""
from __future__ import annotations

from tests.helpers.gateway import make_pd_gateway, make_single_gateway


def test_passthrough_routes_are_explicit_per_topology():
    _, pd_topo = make_pd_gateway()
    _, single_topo = make_single_gateway()

    assert single_topo.route_passthrough("POST", "/tokenize").backends == ("single",)
    assert single_topo.route_passthrough("POST", "/start_profile").backends == ("single",)
    assert pd_topo.route_passthrough("POST", "/tokenize").backends == ("decode", "prefill")
    assert pd_topo.route_passthrough("POST", "/start_profile").aggregate == "all"
    assert not single_topo.route_passthrough("GET", "/unknown").supported
