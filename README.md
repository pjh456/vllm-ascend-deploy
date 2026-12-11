# vLLM Ascend 单机部署骨架

本项目提供基于 Docker Compose 的 vLLM Ascend 单机部署骨架，支持 PD 分离与单实例聚合两种模式：

- **PD 模式（默认）**：Prefill / Decode 分离（1P1D）。请求经 PD shim 编排，KV 缓存由 Mooncake 与 MemCache 组成分层池。
- **单实例模式**：Prefill 与 Decode 在同一 vLLM 进程中完成，直接暴露 OpenAI 兼容 API，适用于无法在 1P1D 拓扑中容纳的大模型。

设计目标是将单机部署中容易出错的环节固化为可复用模板：

- 每个推理进程独立运行在一个容器中，`PID 1` 即 vLLM，信号直接传递，不引入 shell supervisor。
- 启动参数由环境变量按统一命名规则生成，避免在脚本中维护冗长的命令行。
- 健康检查采用事件驱动方式（`start_interval` 与 `depends_on: service_healthy`），不依赖固定等待时间。
- 主机相关配置（IP、网卡、设备节点、模型路径、缓存池大小）集中存放在被 Git 忽略的目录中。

## 架构

### PD 模式

```
                 client (OpenAI 兼容协议)
                              │
                              ▼
                 ┌────────────────────────────┐
                 │ router :8080               │  PD shim (shim/pd_proxy.py)
                 │ PD 编排 / 重试 / 熔断       │  metrics :29000
                 └────────────┬───────────────┘
                              │ 一次请求两跳
              ┌───────────────┴───────────────┐
              ▼                               ▼
   ┌────────────────────┐          ┌────────────────────┐
   │ prefill :8100      │          │ decode  :8200      │
   │ NPU 0-3, TP4       │  ──KV──▶ │ NPU 4-7, TP4       │
   └────────────────────┘          └────────────────────┘
              │                               │
              └───────────┬───────────────────┘
                          ▼
        kv-master :50088（Mooncake master）
        kv-meta   :5000/6000/8000（memcache MetaService）
        mmc-shm（P/D 共享的 /dev/shm，KV 池）
```

- **prefill** 仅执行 prefill，并返回 `kv_transfer_params`。
- **decode** 拉取 KV 缓存后逐 token 生成。
- **router** 将一次客户端请求拆分为 P → D 两跳，并负责重试与熔断。
- **kv-master / kv-meta** 提供 KV 传输与缓存池的元数据服务，独立于推理引擎生命周期。

### 单实例模式

`STACK_MODE=single` 时仅启动一个推理引擎，不启动 router、Mooncake master 与 PD shim：

```
                 client (OpenAI 兼容协议)
                              │
                              ▼
                 ┌────────────────────────────┐
                 │ single :8080               │  一个 vLLM 进程
                 │ NPU 0-7, TP8               │  prefill + decode 聚合
                 └────────────────────────────┘
```

单实例模式启用 KV 池时仍会启动 MemCache MetaService（`kv-meta`）。`/dev/shm` 由 `mmc-shm` 提供，容量由 `MMC_SHM_SIZE` 控制。

### PD Proxy 实现（ROUTER_IMPL）

`router` 支持两种 PD proxy，由 `hosts/<host>/.env` 中的 `ROUTER_IMPL` 选择：

| 值 | 实现 | 流程 | 适用场景 |
|---|---|---|---|
| `pd`（默认） | `shim/pd_proxy.py` | P 先执行 prefill，D 再按 `kv_transfer_params` 拉取 KV | Mooncake pull、现有稳定路径 |
| `layerwise` | `shim/load_balance_proxy_layerwise_server_example.py` | D 先分配 block，经 proxy `/v1/metaserver` 将目的参数交给 P，P 按层 push | Mooncake V2 `use_layerwise`、AscendStore layerwise |

切换到 `layerwise` 时必须同时满足以下条件：

1. `kv-p.json` 与 `kv-d.json` 中的 Mooncake 子连接器设置 `"use_layerwise": true`。
2. 若 AscendStore 启用共享 buffer（`use_layerwise` 与 `layerwise_num_shared_buffers`），依赖上述 push 路径提供 slot-release fence。
3. `make check` 会对以上配置进行一致性校验，缺失时直接报错。

`layerwise` 为官方实验路径（D-first），主要差异是控制流反转与 `/v1/metaserver`。仓库内副本补充了 `/v1/models` 透传，其余逻辑与官方示例一致。

## 前置条件

- 单机 Ascend 910B（8 卡），CANN 与 driver 已正确安装，`npu-smi info` 输出正常。
- Docker Engine 与 Compose v2.20+（需要 `start_interval` 与 `depends_on: service_healthy`）。
- vLLM Ascend 镜像，版本记录在 `versions.env`。
- 模型权重；使用投机解码时还需对应的 draft 模型。

## 快速开始

```bash
git clone REPO_URL vllm-ascend-deploy
cd vllm-ascend-deploy

# 1. 生成主机配置（生成的目录会被 .gitignore 忽略；按部署模式二选一）
make init HOST=node1              # PD 模式
make init HOST=node1 MODE=single  # 单实例模式

# 2. 填写 hosts/<host>/ 下的配置
#    .env / runtime.env / host.yaml / mooncake.json
#    kv-p.json / kv-d.json / p-additional.json / d-additional.json
#    单实例还需配置 s-additional.json / engram.json
#    需要叠加 XliteGraph 等额外配置时参考 xlite.json（见 docs/configuration.md）
#    mmc-local.conf / mmc-meta.conf

# 3. router 使用 shim，复用 vLLM 镜像，无需额外构建

# 4. 校验配置
make check HOST=node1

# 5. 预览最终启动参数（不启动推理）
#    PD 模式默认查看 prefill，单实例模式默认查看 single
make args HOST=node1
make args HOST=node1 SERVICE=decode

# 6. 启动
make up HOST=node1

# 7. 查看状态
make ps HOST=node1
make logs HOST=node1
```

`make up` 会根据 `STACK_MODE` 启动对应 profile。PD 模式需等待 prefill 与 decode 的 `/health` 均通过后才启动 router，默认最长等待 30 分钟；单实例模式仅等待 `single` 的 `/health`。

## 目录结构

```
.
├── compose.yaml                 # 服务编排，全部使用 ${VAR}
├── Makefile                     # init / check / args / up / down / logs
├── versions.env.example         # 镜像与组件版本（复制为 versions.env）
├── env/
│   └── common.env               # 与加速器无关的通用环境变量（提交）
├── engine/
│   ├── common.sh                # 派生值、库路径、额外包安装、capture 计算
│   ├── build_args.sh            # 环境变量 -> vLLM CLI 参数
│   ├── prefill.sh               # PD 模式：exec vllm serve
│   ├── decode.sh                # PD 模式：exec vllm serve
│   └── single.sh                # 单实例模式：exec vllm serve
├── shim/
│   ├── pd_proxy.py              # P-first PD proxy（ROUTER_IMPL=pd）
│   ├── load_balance_proxy_layerwise_server_example.py
│   │                            # D-first layerwise proxy（ROUTER_IMPL=layerwise）
│   └── router_entry.py          # 按 ROUTER_IMPL 选择 proxy 并转换参数
├── router/
│   └── Dockerfile               # 可选：vllm-router 镜像（当前未使用）
├── scripts/
│   ├── init.sh                  # 生成 hosts/<host>/ 模板
│   ├── check.py                 # 配置自检
│   ├── bench.py                 # 基准测试
│   ├── bench_long.py            # 长 prompt 冷启动基准
│   ├── perf.sh                  # 性能诊断入口
│   └── trace_top.py             # trace 算子耗时汇总
├── systemd/
│   └── vllm-stack@.service      # 开机启动（配合 restart: "no"）
├── docs/                        # 配置、运维、性能与故障排查文档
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
    ├── mmc-local.conf.example
    └── mmc-meta.conf.example
```

仓库只保留 `*.example` 模板。真实的 `hosts/<host>/` 与 `versions.env` 由 `make init` 生成，并被 `.gitignore` 忽略。

## 常用命令

| 命令 | 作用 |
|---|---|
| `make init HOST=node1 [MODE=single]` | 从 `*.example` 生成 `hosts/<host>/` 与 `versions.env` |
| `make check HOST=node1` | 校验路径、端口、JSON、TP/world_size 一致性与 `compose config`（按 `STACK_MODE`） |
| `make args HOST=node1 [SERVICE=decode]` | 以 `DRY_RUN=1` 打印最终参数；单实例模式默认打印 `single` |
| `make up HOST=node1` | 执行 `check` 后按 `STACK_MODE` 启动对应 profile，并等待健康检查 |
| `make down HOST=node1` | 停止并移除容器，同时删除 `mmc-shm` 卷 |
| `make logs HOST=node1` | 跟踪日志 |
| `make ps HOST=node1` | 查看状态 |
| `make up-service HOST=node1 SERVICE=router` | 仅重建单个服务，不处理依赖服务 |
| `make restart-service HOST=node1 SERVICE=router` | 仅重启单个服务，不重新读取配置 |
| `make router HOST=node1` | 重建 router 服务 |
| `make perf HOST=node1 ARGS="bench\|profile\|collect\|logstats ..."` | 性能诊断：指标采集、trace、现场取证 |
| `make install-unit` | 渲染并安装 systemd 单元（需要 sudo） |

`HOST` 可以包含点号（例如 `1.2`），Makefile 会自动将项目名转换为合法形式（`vllm-1-2`）。

## 文档

- [配置参考](docs/configuration.md)：环境变量层级、参数命名约定、源码分支切换、额外 Python 包、additional-config 与 KV 连接器。
- [单实例部署](docs/single-instance.md)：模式切换、与 PD 的差异，以及 Qwen3.8-Flash-Next 参考配置。
- [性能诊断与测量记录](docs/performance.md)：指标采集、图覆盖、算子 trace、现场取证与历史测量记录。
- [运行与维护](docs/operations.md)：启动/关闭语义、关键运行约束与推送前检查。
- [故障排查](docs/troubleshooting.md)：常见故障现象与排查方向。
- [已知限制与设计取舍](docs/design.md)：适用范围、已知限制与设计决策。

## License

本项目使用 MIT License，详见 `LICENSE`。
