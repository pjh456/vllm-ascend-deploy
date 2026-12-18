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


class FakeBackend:
    def __init__(self, role="single", host="127.0.0.1", port=8300, client=None):
        self.role = role
        self.host = host
        self.port = port
        self.client = client


class FakeTopology:
    """最小 Topology 实现，供路由/生命周期测试注入，不访问网络。"""

    def __init__(
        self,
        name="fake",
        *,
        backends=None,
        ready=True,
        generation=None,
        open_error=None,
        models_content=b'{"data":[]}',
        models_error=None,
        reset_failures=None,
        passthrough_route=None,
    ):
        self.name = name
        self.backends = backends or {"single": FakeBackend("single")}
        self.ready = ready
        self.generation = generation
        self.open_error = open_error
        self.models_content = models_content
        self.models_error = models_error
        self.reset_failures = reset_failures or []
        self.passthrough_route = passthrough_route
        self.started = False
        self.closed = False
        self.open_calls = []
        self.reset_calls = []

    async def start(self):
        self.started = True

    async def close(self):
        self.closed = True

    def backend_readiness(self):
        return {role: self.ready for role in self.backends}

    def is_ready(self):
        return self.ready

    def healthcheck_fields(self):
        return {"fake_ready": self.ready}

    def backend_client(self, role):
        return self.backends[role]

    def route_passthrough(self, method, path):
        from gateway.contracts import PassthroughRoute

        if self.passthrough_route is not None:
            return self.passthrough_route
        if path == "/tokenize" or path.startswith("/v1/models/"):
            return PassthroughRoute(backends=tuple(self.backends), aggregate="first")
        return PassthroughRoute()

    async def fetch_models(self, request_id):
        if self.models_error is not None:
            raise self.models_error
        return self.models_content

    async def reset_prefix_cache(self, params):
        self.reset_calls.append(params)
        return list(self.reset_failures)

    async def open_generation(self, api, payload, ctx):
        self.open_calls.append((api, payload))
        if self.open_error is not None:
            raise self.open_error

        async def gen():
            events = self.generation
            if events is None:
                from gateway.sse import OutputEvent

                events = [
                    OutputEvent(
                        obj={
                            "choices": [{"message": {"content": "ok"}, "text": "ok"}],
                            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                        }
                    )
                ]
            for event in events:
                if isinstance(event, bytes):
                    from gateway.sse import OutputEvent

                    yield OutputEvent(raw=event)
                else:
                    yield event

        return gen()
