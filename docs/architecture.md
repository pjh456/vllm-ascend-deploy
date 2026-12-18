# 架构与仓库结构

本文档描述部署骨架的两种运行模式、统一网关与拓扑适配层、对外接口契约、仓库目录结构以及测试与可测试性设计。部署流程见 [README](../README.md)，运维命令见 [运行与维护](operations.md)，日志与监控字段见 [日志与监控](logging.md)，配置项见 [配置参考](configuration.md)。

## 总体结构

所有模式共用同一个对外入口：`router` 容器运行 `shim/gateway`（`ROUTER_IMPL=layerwise` 例外，见下文）。

```text
                         client (OpenAI / vLLM 原生接口)
                                      │
                                      ▼
                       ┌──────────────────────────────┐
                       │ router (gateway) : ROUTER_PORT│
                       │                              │
                       │ 请求校验 / 并发限制 / 取消    │
                       │ 就绪门控 / SSE 中继 / 观测    │
                       │ /health /healthcheck /metrics │
                       └──────────────┬───────────────┘
                                      │ Topology 协议
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
            PDTopology (STACK_MODE=pd)          SingleTopology
                    │                          (STACK_MODE=single)
       ┌────────────┴────────────┐                  │
       ▼                         ▼                  ▼
 prefill :P_PORT           decode :D_PORT       single :S_PORT
  NPU 0-3, TP4              NPU 4-7, TP4          NPU 0-7, TP8
       │                         │
       └────────────┬────────────┘
                    ▼
      kv-master :50088（Mooncake master，仅 PD）
      kv-meta :5000/6000/8000（memcache MetaService，PD 与 single）
      mmc-shm（共享 /dev/shm KV 池）
```

图示 NPU 划分为模板示例（4+4 与 8）；实际映射由 `hosts/<host>/host.yaml` 与 `*_NPUS` 决定。

- **router/gateway**：对外接口契约的唯一实现方。生成请求经统一校验、inflight 限制、取消与释放、响应中继（SSE/非流式归一化）、观测指标和日志。
  - 进程入口 `shim/router_entry.py` 调用 `gateway.config.load_settings()` 把环境变量一次性读入可注入的 `GatewayConfig`；`app.py` 只负责生命周期与生成请求编排，HTTP 适配位于 `routes/`（`core.py`、`monitor.py`、`passthrough.py`），纯请求逻辑位于 `request.py`，启动日志 tail 位于 `startup_logs.py`。
  - 各组件（`Backend`/`ReadinessMonitor`、`RequestRegistry`、`SqliteSpool`/`SpoolWriter`/`BatchExporter`、capture、metrics）接收显式配置/回调/客户端，不在运行时散读全局环境变量；所有原有环境变量名保持不变。
- **PDTopology**：`STACK_MODE=pd` 时使用。一次请求拆成 P → D 两跳：P 执行 prefill 并返回 `kv_transfer_params`，D 按参数拉取 KV 后逐 token 生成；PD 专属的请求改写、重试与 recompute 续写全部封装在该适配器内。
- **SingleTopology**：`STACK_MODE=single` 时使用。一次请求直达 `single` 引擎，不注入 `kv_transfer_params`、不修改 `max_tokens`、不做 prefill/recompute。
- **kv-master / kv-meta**：提供 KV 传输与缓存池的元数据服务，独立于推理引擎生命周期。`kv-master`（Mooncake master）仅 PD 模式启动；`kv-meta` 的 profile 为 `["pd", "single"]`，且 `single` 显式 `depends_on` 它，因此单实例模式也会启动 `kv-meta`（即使不配置 KV 池）。
- **layerwise 拓扑**：`STACK_MODE=pd` 且 `ROUTER_IMPL=layerwise` 时，`router_entry.py` 仍启动独立的官方 D-first proxy 进程（`shim/load_balance_proxy_layerwise_server_example.py`），作为后续迁移到 `Topology` 协议的过渡实现；`single` 模式忽略 `ROUTER_IMPL`。

## 对外接口契约

两种 `STACK_MODE` 下，客户端都访问 `BIND_IP:ROUTER_PORT`，行为由 gateway 统一保证：

| 接口 | 说明 |
|---|---|
| `POST /v1/completions`、`POST /v1/chat/completions` | 生成接口；流式/非流式、错误格式、就绪 503、inflight 429 行为一致；响应头带 `X-Request-Id` |
| `GET /v1/models` | 由当前拓扑选择后端透传（PD 依次尝试 P/D；single 走 single） |
| `GET /health`、`GET /healthcheck` | 同一个就绪检查响应；就绪 200，否则 503。包含 `status`、`mode`、`backends`、`active_requests`、`total_requests`，并附带各拓扑兼容字段（如 `ready_prefill`/`ready_decode` 或 `ready_single`） |
| `GET /metrics` | gateway 自身的 Prometheus 指标（与 PD 时代同名 `pd_proxy_*`，另有 `gateway_*` 指标） |
| `POST /reset_prefix_cache` | 按拓扑重置后端前缀缓存（支持 `PD_RESET_TOKEN` Bearer 鉴权） |
| 显式透传白名单 | `/tokenize`、`/detokenize`、`/start_profile`、`/stop_profile`、`/pooling`、`/score`、`/v1/score`、`/v1/rerank`、`/v1/embeddings`、`/v1/responses`、`/v1/messages`、`GET /v1/models/{rest}`；single 转发到 single；PD 下 `/start_profile`、`/stop_profile` 双侧 fan-out，其余路径按 decode → prefill 依次尝试 |
| `GET /monitor/*` | 只读监控：活跃请求、完成历史、SSE 生命周期事件、统计、后端列表与 vLLM `/metrics` 代理；默认开启，可用 `PD_MONITOR_TOKEN` 鉴权，`PD_MONITOR=0` 关闭，详见 [日志与监控](logging.md) |

不在白名单中的路径明确返回 404，不做隐式 catch-all 反向代理。

## 端口与启动顺序

| 服务 | 端口 | 说明 |
|---|---|---|
| `router` | `ROUTER_PORT`（默认 8080） | 唯一对外入口，PD 与 single 相同 |
| `prefill` / `decode` | `P_PORT` / `D_PORT`（8100 / 8200） | PD 引擎内部端口 |
| `single` | `S_PORT`（模板默认 8300） | single 引擎内部端口，必须与 `ROUTER_PORT` 不同 |
| `kv-master` | `50088` | Mooncake master，仅 PD |
| `kv-meta` | `5000`、`6000`、`8000`（MetaService / config store / metrics） | KV 元数据服务，PD 与 single 共用 |
| `METRICS_PORT` | 模板 `29000` | 保留配置，仅被 `check.py` 纳入端口冲突检查，当前无监听 |

- `router` 启动后自行轮询后端 `/v1/models` 判断就绪，不依赖 Compose 对具体引擎的 `depends_on`；`make up --wait` 同时等待引擎与 router 健康检查。
- 后端连续失败达到 `PD_BACKEND_FAILURES_BEFORE_DOWN`（默认 2）次才摘除，恢复后自动重新服务；未就绪期间生成请求返回 503 `backends_not_ready`。
- `make up` 会根据 `STACK_MODE` 启动对应 profile；单实例模式需等待 `kv-meta`、`single` 与 `router` 健康。
- 完整启动/停止语义与健康检查命令见 [运行与维护](operations.md)。

## Topology 适配协议

`shim/gateway/contracts.py` 定义 `Topology` 协议：

- `start()` / `close()`：创建并关闭后端客户端、启动/停止就绪轮询与启动日志任务；
- `backend_readiness()` / `is_ready()` / `healthcheck_fields()`：向 gateway 报告各后端就绪状态；
- `open_generation(api, payload, ctx)`：执行当前拓扑的生成编排，返回统一 `OutputEvent` 流；上游非 2xx 抛 `UpstreamHTTPError`，连接失败抛 `BackendUnavailable`；
- `fetch_models()` / `reset_prefix_cache()` / `route_passthrough()`：模型列表、缓存重置与显式透传路由决策；
- `backend_client(role)`：供 gateway 执行透传。

gateway 与拓扑的边界：

- **gateway 负责**：请求 JSON 校验、body/inflight 限制、客户端断开取消、统一的错误响应与 SSE 编码、非流式整包缓冲、usage/cached_tokens 精确观测、请求生命周期 registry、`/monitor/*` 接口、token capture/repetition、指标与请求日志。
- **拓扑负责**：上游调用与重试策略、PD 预填充与 KV 参数传递、recompute 续写、后端角色与就绪轮询、透传路径的后端选择。

PD 拓扑的五条正确性不变量（修改 `shim/gateway/topologies/pd.py` 时勿破坏）：

1. 每条路径（正常/断开/异常/重试）都释放 active 计数，且只释放一次（由 gateway `finalize` 统一保证）；
2. 提交 200 响应头之前预开 decode 流：decode 侧 4xx/5xx 能返回真实状态码，预读首 chunk 重放回流中；
3. 监听客户端断开并取消任务，释放由 gateway finally 完成；
4. `stop_reason == "recomputed"` 时把已生成 token 拼回 prompt 重新 prefill 续跑；
5. 首个 chunk 已发给客户端之后绝不重试。

## PD 模式

```text
client → router :8080 → prefill :8100 → decode :8200 → client
```

- **prefill** 仅执行 prefill，返回 `kv_transfer_params`。
- **decode** 拉取 KV 缓存后逐 token 生成。
- **PDTopology** 负责重试、KV 参数清洗、recompute 续写与 cached_tokens 合并。

## 单实例模式

```text
client → router :8080 → single :8300 → client
```

`STACK_MODE=single` 时启动 `kv-meta`、`single` 与 `router`；不启动 `kv-master` / `prefill` / `decode`。`single` 引擎的 OpenAI 兼容接口只监听内部 `S_PORT`，客户端统一经 `router` 访问。即使 `S_KV_TRANSFER_CONFIG` 留空、不使用 KV 池，`kv-meta` 也会运行。

`/dev/shm` 由 `mmc-shm` 提供，容量由 `MMC_SHM_SIZE` 控制。单实例的迁移步骤、差异对照与参考配置见 [单实例部署](single-instance.md)。

## 仓库结构

```text
.
├── .github/workflows/ci.yml     # 纯 CPU CI：pytest、compileall、shell 语法、YAML 校验
├── compose.yaml                 # 服务编排，全部使用 ${VAR}
├── Makefile                     # init / check / args / up / down / logs / test 等
├── pytest.ini                   # pytest 配置（testpaths=tests）
├── requirements-test.txt        # CI / 本地测试依赖
├── LICENSE                      # MIT License
├── versions.env.example         # 镜像与组件版本（复制为 versions.env）
├── env/
│   └── common.env               # 与加速器无关的通用环境变量（提交）
├── engine/
│   ├── lib.sh                   # 纯函数库：参数生成、capture/compilation、pin_git_source（无顶层副作用）
│   ├── common.sh                # 运行时初始化：派生值、git pin、缓存探针、pip、LD_PRELOAD
│   ├── build_args.sh            # 兼容入口：加载 lib.sh
│   ├── root_init.sh             # 容器 root 阶段后 setpriv 降权到 vllm 账号
│   ├── log_dedupe.py            # 引擎日志 supervisor（DedupeProcessor 纯状态机 + RawLog + 子进程转发）
│   ├── prefill.sh               # PD 模式：exec log_dedupe.py -- vllm serve
│   ├── decode.sh                # PD 模式：exec log_dedupe.py -- vllm serve
│   └── single.sh                # 单实例模式：exec log_dedupe.py -- vllm serve
├── shim/
│   ├── gateway/
│   │   ├── app.py               # Gateway 生命周期、生成请求编排、create_app/main
│   │   ├── request.py           # 纯逻辑：错误载荷、usage 注入/隐藏、响应块观测、SSE 中继
│   │   ├── routes/              # FastAPI 适配：core / monitor / passthrough 路由注册
│   │   ├── contracts.py         # Topology 协议、RequestContext、错误类型、透传白名单
│   │   ├── backends.py          # 后端客户端与就绪轮询（可注入 settings/client/回调）
│   │   ├── config.py            # load_settings() 与完整 GatewayConfig
│   │   ├── monitor.py           # 活跃请求 registry、完成历史、SSE 事件总线
│   │   ├── spool.py             # SQLite 本地事件缓存、批处理与远程 exporter 预留
│   │   ├── capture.py           # token capture / repetition 调试记录（CaptureWriter 注入）
│   │   ├── sse.py               # SSE/JSON 编解码与 OutputEvent
│   │   ├── metrics.py           # Prometheus Metrics 门面（enabled 由配置注入）
│   │   ├── startup_logs.py      # P/D 启动日志 tail（可注入 sleep）
│   │   └── topologies/
│   │       ├── pd.py            # P-first PD 拓扑
│   │       └── single.py        # 单实例一跳拓扑
│   ├── load_balance_proxy_layerwise_server_example.py
│   │                            # 官方 D-first layerwise proxy（ROUTER_IMPL=layerwise）
│   └── router_entry.py          # 启动模式选择（parse/resolve/build_config/create_topology 可单测）
├── router/
│   └── Dockerfile               # 可选：vllm-router 镜像（当前未使用）
├── scripts/
│   ├── init.sh                  # 生成 hosts/<host>/ 模板并创建 vllm 账号
│   ├── check.py                 # CLI 入口：编排 deploycheck 规则与宿主适配器
│   ├── deploycheck/
│   │   ├── config.py            # 环境/大小/路径/kv connector 纯解析
│   │   ├── rules.py             # 纯配置规则校验（无 I/O 副作用）
│   │   ├── host.py              # 宿主探测适配器（文件 / /proc / docker / git / getent）
│   │   ├── hugepages.py         # hugepages 纯评估
│   │   ├── actions.py           # 权限修复/建账号等显式副作用动作
│   │   └── compile_cache.py     # 编译缓存戳探针（Host 注入，可离线测试）
│   ├── setup-vllm-user.sh       # 创建引擎专用 vllm 服务账号（默认 uid 1500）
│   ├── cleanup-hugepages.sh     # 清理 /dev/hugepages/memfabric_hybrid_* 残留
│   ├── bench.py                 # 基准测试（session 可注入，requests 可选）
│   ├── bench_long.py            # 长 prompt 冷启动基准
│   ├── kv_stress.py             # KV 池压力/稳定性工具
│   ├── kv_watch.sh              # 跟踪 P/D/router 的 KV/offload 日志
│   ├── perf.sh                  # 性能诊断入口（直连引擎内部端口）
│   ├── trace_top.py             # trace 算子耗时汇总
│   ├── npu-irq-affinity.py      # 宿主机 NPU SQ/CQ IRQ 亲和性设置
│   └── quality/                 # evalscope 精度 gate 与结果对比脚本（run_eval.sh / compare_eval.py）
├── tests/                       # 模块化测试树（见下）
├── systemd/
│   ├── vllm-stack@.service      # 栈开机启动（配合 restart: "no"）
│   └── npu-irq-affinity.service # NPU IRQ 亲和性 oneshot 单元
├── docs/                        # 架构、配置、日志、运维、性能、单实例、设计取舍与故障排查文档
└── hosts/
    ├── .env.example             # 主机与引擎参数模板
    ├── runtime.env.example      # 加速器/镜像相关的环境变量模板
    ├── host.yaml.example        # 设备节点与挂载模板
    ├── kv-p.json.example        # KV 连接器配置模板
    ├── kv-d.json.example
    ├── p-additional.json.example
    ├── d-additional.json.example
    ├── s-additional.json.example # 单实例 additional-config 模板
    ├── xlite.json.example       # additional-config 覆盖片段（XliteGraph 等，可选）
    ├── engram.json.example      # 单实例 Engram/PLE 模板
    ├── kv-single.json.example   # 单实例 MemCache KV 池（kv_both）模板
    ├── profiler.json.example    # torch profiler 配置模板（按需复制为 hosts/<host>/profiler*.json）
    ├── mooncake.json.example
    ├── mmc-local.conf.example
    └── mmc-meta.conf.example
```

仓库只保留 `*.example` 模板。真实的 `hosts/<host>/` 与 `versions.env` 由 `make init` 生成，并被 `.gitignore` 忽略；`profiler.json` 不会由 `init.sh` 自动复制，需要时手动从 `hosts/profiler.json.example` 复制。

## 可测试性与依赖注入

- **配置**：`gateway/config.py` 的 `GatewayConfig` 覆盖全部 gateway 运行参数，`load_settings(env=None)` 解析环境变量（变量名与旧实现完全一致，`PD_MONITOR_SPOOL_TTL` 支持 `24h` 等时长后缀，大小字段支持 `k/m/g/t` 后缀）；`router_entry.build_config` 叠加 CLI 覆盖。兼容旧模块级常量访问通过惰性 `config.__getattr__` 提供。
- **HTTP/业务分离**：`app.py` 保留 `Gateway` 对外方法但委托给 `routes/*` 与 `request.py`；`routes` 只做 FastAPI 适配，Monitor 的鉴权/参数校验/SSE 与透传 header 过滤/fan-out 可独立单测。
- **组件注入**：`Backend`/`ReadinessMonitor` 接收 `cfg`、`client`、`on_ready_change`、`sleep`；拓扑接收 `sleep_fn`/`random_fn`/`enable_startup_logs`；`RequestRegistry`/`SqliteSpool`/`SpoolWriter`/`BatchExporter` 显式接收配置；`SpoolWriter` 只停后台任务并 purge，`SqliteSpool.close()` 由 `Gateway` lifespan 负责。`capture` 通过 `CaptureWriter` 写入，`metrics` 通过 `Metrics(enabled=...)` 门控。
- **脚本拆分**：`scripts/check.py` 仅是 CLI 编排；`scripts/deploycheck/rules.py` 为纯规则校验（文件查找/JSON 解析通过 `fs` 读取），宿主访问集中在 `host.py`，副作用集中在 `actions.py`/`compile_cache.py`，因此可用临时仓库 + `FakeHost` 离线测试。
- **Engine**：`engine/lib.sh` 无顶层副作用（可在干净环境直接 `source` 做纯函数/参数生成测试）；`engine/common.sh` 保留运行时初始化并在开头 source `lib.sh`；`engine/build_args.sh` 只是兼容入口。`engine/log_dedupe.py` 的过滤/去重规则抽为 `DedupeProcessor` 纯状态机，`RawLog` 目录/tag/pid/轮转阈值可注入。

## 测试组织与运行

测试按模块领域分为 `unit` 与 `integration`，生产模块与测试文件逐一对应；公共构造器在 `tests/helpers/`，`tests/conftest.py` 负责把仓库根与 `shim` 加入 `sys.path` 并清理宿主部署环境变量（`PD_*`/`LB_*`/`QWEN36_*`/`ROUTER_*`/`VLLM_*`、`STACK_MODE`、`BIND_IP`、`OPENAI_API_KEY`、`LOG_DEDUPE_*`、`HOST_ID`、`COMPOSE_PROJECT_NAME` 等）：

```text
tests/
├── conftest.py / helpers/
├── gateway/unit/              # config/contracts/sse/capture/metrics/backends/monitor/spool/request/
│                              # startup_logs/app_lifecycle/monitor_handlers/passthrough
├── gateway/unit/topologies/   # pd_protocol/pd/single
├── gateway/integration/       # single/pd flow、monitor、FastAPI ASGI routes
├── router/unit/               # router_entry 解析/拓扑选择/exec 分支
├── engine/unit/               # log_dedupe、shell 语法
├── engine/integration/        # lib/参数 golden、pin_git_source
├── scripts/unit/              # check 配置/规则/frontend、bench、bench_long、kv_stress、
│                              # trace/compare/irq、init.sh
├── scripts/integration/       # check.py CLI 端到端
├── config/unit/               # 模板合法性、compose 静态契约
└── shell/                     # 可独立运行的 shell 冒烟脚本（同样被 pytest 包装执行）
```

全量测试纯 CPU，不访问真实 NPU/Docker/外部网络，不依赖真实 sleep；运行方式与 CI 命令见 [运行与维护](operations.md)「本地测试与校验」。测试使用 `httpx.MockTransport`、`starlette.testclient.TestClient`（ASGI）与临时目录，Shell/check 测试通过隔离 `PATH` stub、本地 git 与 `FakeHost` 运行。CI（`.github/workflows/ci.yml`）使用同一依赖清单 `requirements-test.txt` 与 `python -m pytest -q tests`。
