# vLLM Ascend 单机部署骨架

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/pjh456/vllm-ascend-deploy/blob/main/LICENSE)

基于 Docker Compose 的 vLLM Ascend 单机部署骨架，面向 8 卡 Ascend 910B，支持 **PD（Prefill / Decode 分离）** 与 **single（单实例聚合）** 两种部署模式。两种模式都通过统一的 `router`（gateway）容器暴露 OpenAI 兼容 API，并共用一套配置校验、健康检查、日志监控与性能诊断工具。

设计目标：一进程一容器、环境变量驱动启动参数、事件驱动健康检查、主机配置与仓库分离。

## 两种部署模式

| 模式 | 对外入口 | 推理拓扑 | KV 基础设施 | 适用场景 |
|---|---|---|---|---|
| **PD**（`STACK_MODE=pd`，默认） | `router`：`ROUTER_PORT`（8080） | `prefill`（`P_PORT` 8100）+ `decode`（`D_PORT` 8200），gateway 的 `PDTopology` 编排 P → D 两跳 | `kv-master`（Mooncake master）+ `kv-meta`（MemCache MetaService），MooncakeConnectorV2 + AscendStore/MemCache | 模型与 KV 池可容纳于 4+4 分卡 |
| **single**（`STACK_MODE=single`） | `router`：`ROUTER_PORT`（8080） | 单个 `single` 引擎（内部 `S_PORT` 8300），gateway 的 `SingleTopology` 一跳直达 | `kv-meta` 总是启动；KV 池可选（AscendStore `kv_both`） | 模型需要 TP8 或无法在 1P1D 中容纳（如 Qwen3.8-Flash-Next） |

PD 模式还支持 `ROUTER_IMPL=layerwise` 切换到官方 D-first layerwise proxy（过渡实现，仅 PD 生效）。

## 核心特性

- **统一入口与接口契约**：`router` 内运行 `shim/gateway`，统一处理请求校验、inflight 限流、客户端断开取消、SSE/非流式中继、错误格式、就绪门控与透传白名单。
- **声明式配置与启动前校验**：`hosts/<host>/` 保存主机专属配置（不进 Git）；`make check` 检查路径、端口、JSON、TP/world_size、NPU 映射、权限、编译缓存与大页。
- **安全降权与缓存复用**：容器 root 阶段后降权到专用 `vllm` 账号；缓存目录宿主机持久化，切换源码分支时按戳自动清理编译缓存。
- **可观测性与调试**：结构化请求日志、`/monitor/*` 只读监控与 SSE 事件流、SQLite 事件 spool、Prometheus 指标、token capture 与重复输出现场记录。
- **纯 CPU 测试与 CI**：按模块组织的 `tests/` 测试树不依赖真实 NPU、Docker 或外部网络。

## 前置条件

- 单机 Ascend 910B（8 卡），CANN 与 driver 已安装，`npu-smi info` 正常。
- Docker Engine 与 Compose v2.20+（需要 `start_interval` 与 `depends_on: service_healthy`）。
- 宿主机存在 `HwHiAiUser` 组与 `/etc/hccn.conf`，部署用户属于 `HwHiAiUser` 组；`make init` / `make check` 会创建并校验专用 `vllm` 服务账号与设备/缓存权限。
- vLLM Ascend 镜像（记录在 `versions.env`）与模型权重；使用投机解码时还需对应的 draft 模型。单实例大模型另有宿主内存要求，见 [单实例部署](docs/single-instance.md)。

完整前置条件、权限细节与运行约束见 [运行与维护](docs/operations.md)。

## 快速开始

```bash
git clone REPO_URL vllm-ascend-deploy
cd vllm-ascend-deploy

# 1. 生成主机配置（hosts/<host>/ 与 versions.env 均被 .gitignore 忽略）
make init HOST=node1              # PD 模式
make init HOST=node1 MODE=single  # 单实例模式

# 2. 填写 hosts/node1/ 下的配置
#    .env / runtime.env / host.yaml / kv-p.json / kv-d.json /
#    p-additional.json / d-additional.json / mmc-local.conf / mmc-meta.conf 等
#    单实例另需 s-additional.json / engram.json / kv-single.json

# 3. 校验配置
make check HOST=node1

# 4. 预览最终启动参数（不启动推理）
make args HOST=node1
make args HOST=node1 SERVICE=decode

# 5. 启动并查看状态
make up HOST=node1
make ps HOST=node1
make logs HOST=node1
```

`make init` 以 `hosts/*.example` 为模板生成真实配置；`make up` 会根据 `STACK_MODE` 启动对应 profile，清理上次残留的 `/dev/hugepages/memfabric_hybrid_*`，执行完整 `check` 后等待引擎与 `router` 健康检查（默认最长 30 分钟，可用 `UP_TIMEOUT` 调整）。停止使用 `make down HOST=node1`（同时删除 `mmc-shm` 卷并清理大页残留）。`single` 的 `S_PORT` 仅是引擎内部端口，客户端统一访问 `ROUTER_PORT`。

## 对外入口与端口概览

| 项目 | 地址 / 端口 | 说明 |
|---|---|---|
| router / gateway | `BIND_IP:ROUTER_PORT`（默认 8080） | 唯一对外入口，PD 与 single 相同 |
| 生成接口 | `POST /v1/completions`、`POST /v1/chat/completions` | 流式 / 非流式，统一错误格式与 `X-Request-Id` |
| 模型列表 | `GET /v1/models` | 按当前拓扑选择后端 |
| 健康检查 | `GET /health`、`GET /healthcheck` | 同一响应；就绪 200，否则 503 |
| 指标 | `GET /metrics` | gateway 自身 Prometheus 指标；引擎指标经 `/monitor/vllm/{role}/metrics` 代理 |
| 监控 | `GET /monitor/*` | 活跃请求、完成历史、SSE 事件、统计、后端列表；`PD_MONITOR_TOKEN` 可开启 Bearer 鉴权 |
| 前缀缓存重置 | `POST /reset_prefix_cache` | 可选 `PD_RESET_TOKEN` 鉴权 |
| 引擎内部端口 | `P_PORT` 8100、`D_PORT` 8200、`S_PORT` 8300 | 仅内部诊断与性能工具直连，不对客户端暴露 |
| KV 基础设施 | `kv-master` 50088（仅 PD）；`kv-meta` 5000 / 6000 / 8000 | 元数据与缓存池服务 |

显式透传白名单（`/tokenize`、`/start_profile`、`/v1/embeddings`、`/v1/messages` 等）与完整接口契约见 [架构与仓库结构](docs/architecture.md)。

## 配置入口

- 仓库只保留 `hosts/*.example` 模板；`make init` 生成被忽略的 `hosts/<host>/` 与 `versions.env`。
- 环境变量分三层，后者覆盖前者：`env/common.env`（提交）→ `hosts/<host>/runtime.env` → `hosts/<host>/.env`；`router` 由 `compose.yaml` 的 `router.environment` 显式透传所需变量。
- 引擎参数按前缀生成 CLI：`COMMON_*` 共享，`P_*` / `D_*` / `S_*` 分别覆盖 prefill / decode / single；`@file` 读取 JSON 配置，`additional-config` 支持逗号分隔多文件深层合并。
- 可用 `make args` 预览最终参数、`make check` 校验配置；完整规则、分支固定、额外 pip 包、KV 连接器与 gateway 运行参数见 [配置参考](docs/configuration.md)。

## 测试与 CI

```bash
python -m pip install -r requirements-test.txt
make test                    # 等价于 python -m pytest -q tests
```

测试位于 `tests/`，按模块领域组织，纯 CPU 运行，不依赖真实 NPU、Docker 或外部网络。CI（`.github/workflows/ci.yml`）在 push 到 `main` 与 PR 时执行 pytest、Python 编译检查、shell 语法与 pin 冒烟脚本、YAML 校验。测试树与依赖注入设计见 [架构与仓库结构](docs/architecture.md)，本地校验命令见 [运行与维护](docs/operations.md)。

## 文档索引

完整文档索引见 [docs/README.md](docs/README.md)：

- [架构与仓库结构](docs/architecture.md)：统一网关与拓扑适配层、对外接口契约、目录结构、测试与可测试性设计。
- [配置参考](docs/configuration.md)：环境变量分层、参数命名约定、路径、分支固定、额外 Python 包、additional-config、KV 连接器与 gateway 运行参数。
- [日志与监控](docs/logging.md)：引擎与 gateway 日志分层/字段、`/monitor/*` API、指标、capture、spool 与 DB exporter。
- [运行与维护](docs/operations.md)：前置条件、常用命令、启动/关闭语义、健康检查、权限/缓存/大页运维、本地测试与推送前检查。
- [单实例部署](docs/single-instance.md)：单实例差异、迁移步骤与参考配置。
- [性能诊断与测量记录](docs/performance.md)：`make perf` 使用方法与一次历史测量记录。
- [故障排查](docs/troubleshooting.md)：常见故障现象与排查方向。
- [已知限制与设计取舍](docs/design.md)：适用范围、已知限制与设计决策。

## License

本项目使用 MITNC-1.0（MIT + NO CLAUDE License），详见 `LICENSE`。
