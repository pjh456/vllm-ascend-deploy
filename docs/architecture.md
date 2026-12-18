# 架构与仓库结构

本文档描述部署骨架的两种运行模式、统一网关与拓扑适配层、对外接口契约与仓库目录结构。部署流程请参阅 [README](../README.md)，日志与监控字段见 [日志与监控](logging.md)。

## 总体结构

所有模式共用同一个对外入口：`router` 容器运行 `shim/gateway`。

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
      kv-master :50088（Mooncake master）
      kv-meta :5000/6000/8000（memcache MetaService）
      mmc-shm（共享 /dev/shm KV 池）
```

- **router/gateway**：对外接口契约的唯一实现方。生成请求经统一校验、inflight 限制、取消与释放、响应中继（SSE/非流式归一化）、观测指标和日志。
- **PDTopology**：`STACK_MODE=pd` 时使用。一次请求拆成 P → D 两跳：P 执行 prefill 并返回 `kv_transfer_params`，D 按参数拉取 KV 后逐 token 生成；PD 专属的请求改写、重试与 recompute 续写全部封装在该适配器内。
- **SingleTopology**：`STACK_MODE=single` 时使用。一次请求直达 `single` 引擎，不注入 `kv_transfer_params`、不修改 `max_tokens`、不做 prefill/recompute。
- **kv-master / kv-meta**：提供 KV 传输与缓存池的元数据服务，独立于推理引擎生命周期。单实例模式也会启动 `kv-meta`（profile 为 `["pd", "single"]`，且 `single` 显式 `depends_on` 它）。
- **layerwise 拓扑**：`STACK_MODE=pd` 且 `ROUTER_IMPL=layerwise` 时，`router_entry.py` 仍启动独立的官方 D-first proxy 进程（`shim/load_balance_proxy_layerwise_server_example.py`），作为后续迁移到 `Topology` 协议的过渡实现；`single` 模式忽略 `ROUTER_IMPL`。

## 对外接口契约

两种 `STACK_MODE` 下，客户端都访问 `BIND_IP:ROUTER_PORT`，行为由 gateway 统一保证：

| 接口 | 说明 |
|---|---|
| `POST /v1/completions`、`POST /v1/chat/completions` | 生成接口；流式/非流式、错误格式、就绪 503、inflight 429 行为一致 |
| `GET /v1/models` | 由当前拓扑选择后端透传（PD 依次尝试 P/D；single 走 single） |
| `GET /health`、`GET /healthcheck` | 同一个就绪检查响应；就绪 200，否则 503。包含 `status`、`mode`、`backends`、`active_requests`、`total_requests`，并附带各拓扑兼容字段 |
| `GET /metrics` | gateway 自身的 Prometheus 指标（与 PD 时代同名 `pd_proxy_*`） |
| `POST /reset_prefix_cache` | 按拓扑重置后端前缀缓存（支持 `PD_RESET_TOKEN` Bearer 鉴权） |
| 显式透传白名单 | `/tokenize`、`/detokenize`、`/start_profile`、`/stop_profile`、`/pooling`、`/score`、`/v1/score`、`/v1/rerank`、`/v1/embeddings`、`/v1/responses`、`/v1/messages`、`GET /v1/models/{rest}`；single 转发到 single，PD 按路径选择单后端或双侧 fan-out |
| `GET /monitor/*` | 只读监控：活跃请求、完成历史、SSE 生命周期事件、统计、后端列表与 vLLM `/metrics` 代理；默认开启，可用 `PD_MONITOR_TOKEN` 鉴权，详见 [日志与监控](logging.md) |

不在白名单中的路径明确返回 404，不做隐式 catch-all 反向代理。

## 端口与启动顺序

| 服务 | 端口 | 说明 |
|---|---|---|
| `router` | `ROUTER_PORT`（默认 8080） | 唯一对外入口，PD 与 single 相同 |
| `prefill` / `decode` | `P_PORT` / `D_PORT`（8100 / 8200） | PD 引擎内部端口 |
| `single` | `S_PORT`（模板默认 8300） | single 引擎内部端口，必须与 `ROUTER_PORT` 不同 |
| `kv-master` / `kv-meta` | 50088 / 5000,6000,8000 | KV 基础设施 |

- `router` 启动后自行轮询后端 `/v1/models` 判断就绪，不依赖 Compose 对具体引擎的 `depends_on`；`make up --wait` 同时等待引擎与 router 健康检查。
- 后端连续失败达到 `PD_BACKEND_FAILURES_BEFORE_DOWN`（默认 2）次才摘除，恢复后自动重新服务；未就绪期间生成请求返回 503 `backends_not_ready`。
- `make up` 会根据 `STACK_MODE` 启动对应 profile；单实例模式需等待 `kv-meta`、`single` 与 `router` 健康。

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

`/dev/shm` 由 `mmc-shm` 提供，容量由 `MMC_SHM_SIZE` 控制。

## 仓库结构

```text
.
├── compose.yaml                 # 服务编排，全部使用 ${VAR}
├── Makefile                     # init / check / args / up / down / logs
├── versions.env.example         # 镜像与组件版本（复制为 versions.env）
├── env/
│   └── common.env               # 与加速器无关的通用环境变量（提交）
├── engine/
│   ├── common.sh                # 派生值、库路径、额外包安装、capture 计算
│   ├── build_args.sh            # 环境变量 -> vLLM CLI 参数
│   ├── root_init.sh             # 容器 root 阶段后 setpriv 降权到 vllm 账号
│   ├── log_dedupe.py            # 引擎日志 supervisor（去重/原始落盘/信号转发）
│   ├── prefill.sh               # PD 模式：exec log_dedupe.py -- vllm serve
│   ├── decode.sh                # PD 模式：exec log_dedupe.py -- vllm serve
│   └── single.sh                # 单实例模式：exec log_dedupe.py -- vllm serve
├── shim/
│   ├── gateway/
│   │   ├── app.py               # 统一 HTTP 契约、请求生命周期、响应中继
│   │   ├── contracts.py         # Topology 协议、RequestContext、错误类型、透传白名单
│   │   ├── backends.py          # 后端客户端与通用就绪轮询
│   │   ├── config.py            # 环境变量与 GatewayConfig
│   │   ├── monitor.py           # 活跃请求 registry、完成历史、SSE 事件总线
│   │   ├── spool.py             # SQLite 本地事件缓存、批处理与远程 exporter 预留
│   │   ├── capture.py           # token capture / repetition 调试记录
│   │   ├── sse.py               # SSE/JSON 编解码与 OutputEvent
│   │   ├── metrics.py           # Prometheus 指标
│   │   └── topologies/
│   │       ├── pd.py            # P-first PD 拓扑
│   │       └── single.py        # 单实例一跳拓扑
│   ├── load_balance_proxy_layerwise_server_example.py
│   │                            # 官方 D-first layerwise proxy（ROUTER_IMPL=layerwise）
│   └── router_entry.py          # 按 STACK_MODE/ROUTER_IMPL 启动 gateway 或 layerwise proxy
├── router/
│   └── Dockerfile               # 可选：vllm-router 镜像（当前未使用）
├── scripts/
│   ├── init.sh                  # 生成 hosts/<host>/ 模板
│   ├── check.py                 # 配置自检、权限/账号与编译缓存戳检查
│   ├── setup-vllm-user.sh       # 创建引擎专用 vllm 服务账号（默认 uid 1500）
│   ├── bench.py                 # 基准测试
│   ├── bench_long.py            # 长 prompt 冷启动基准
│   ├── kv_stress.py             # KV 池压力/稳定性工具
│   ├── kv_watch.sh              # 跟踪 P/D/router 的 KV/offload 日志
│   ├── perf.sh                  # 性能诊断入口（直连引擎内部端口）
│   ├── trace_top.py             # trace 算子耗时汇总
│   └── quality/                 # evalscope 精度 gate 与结果对比脚本
├── tests/                       # gateway/topology 回归测试与 pin_git_source 冒烟测试
├── systemd/
│   └── vllm-stack@.service      # 开机启动（配合 restart: "no"）
├── docs/                        # 架构、日志、配置、运维、性能与故障排查文档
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
    ├── profiler.json.example    # torch profiler 配置模板
    ├── mooncake.json.example
    ├── mmc-local.conf.example
    └── mmc-meta.conf.example
```

仓库只保留 `*.example` 模板。真实的 `hosts/<host>/` 与 `versions.env` 由 `make init` 生成，并被 `.gitignore` 忽略。
