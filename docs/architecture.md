# 架构与仓库结构

本文档描述部署骨架的两种运行模式、PD 代理实现与仓库目录结构。部署流程请参阅 [README](../README.md)。

## PD 模式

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

## 单实例模式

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

## PD Proxy 实现（ROUTER_IMPL）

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

## 仓库结构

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
├── docs/                        # 架构、配置、运维、性能与故障排查文档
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
