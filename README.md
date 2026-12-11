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
#    需要叠加 XliteGraph 等额外配置时参考 xlite.json（见「additional-config 叠加」）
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

## 配置体系

### 三层环境变量

`compose.yaml` 按顺序向引擎服务注入三个环境文件，后者覆盖前者：

| 文件 | 内容 | 是否提交 |
|---|---|---|
| `env/common.env` | 与加速器无关的通用变量（`OMP_*`、`PYTHONHASHSEED`） | 是 |
| `hosts/<host>/runtime.env` | 加速器/镜像相关变量（`HCCL_*`、`ASCEND_*`、`PYTORCH_NPU_ALLOC_CONF`） | 否 |
| `hosts/<host>/.env` | IP、网卡、端口、模型路径、引擎参数、KV 连接器 | 否 |

`HCCL_IF_IP`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`、`HCCL_SOCKET_IFNAME` 由 `BIND_IP` 与 `NIC` 在 `engine/common.sh` 中派生，无需重复配置。

### 参数命名约定

`engine/build_args.sh` 将环境变量转换为 CLI 参数：

| 写法 | 结果 |
|---|---|
| `COMMON_MAX_MODEL_LEN=262144` | `--max-model-len 262144`（P/D/单实例共享） |
| `P_GPU_MEMORY_UTILIZATION=0.85` | `--gpu-memory-utilization 0.85`（仅 prefill） |
| `D_MAX_NUM_BATCHED_TOKENS=1536` | `--max-num-batched-tokens 1536`（仅 decode） |
| `S_PORT=8080` | `--port 8080`（仅单实例，同时为对外端口） |
| `COMMON_ENABLE_PREFIX_CACHING=true` | `--enable-prefix-caching`（布尔 flag） |
| `COMMON_ENABLE_PREFIX_CACHING=false` | 不添加该参数 |
| `P_KV_TRANSFER_CONFIG=@/opt/vllm/hosts/<host>/kv-p.json` | 参数值从 JSON 文件读取 |
| `S_ENGRAM_CONFIG=@/opt/vllm/hosts/<host>/engram.json` | 读取为 `--engram-config '<json>'` |
| `S_KV_TRANSFER_CONFIG=@/opt/vllm/hosts/<host>/kv-single.json` | 读取为 `--kv-transfer-config '<json>'` |
| `EXTRA_PIP_PACKAGES=xlite==0.2.0rc5` | 启动前安装到缓存目录，不生成 CLI 参数 |

规则：

- 变量名转为小写，下划线转为连字符。
- `P_` / `D_` / `S_` 同名键覆盖 `COMMON_` 键。
- 不以上述前缀开头的变量仅作为配置，不生成参数。
- 无法通过名称推导的参数需要显式映射：`TP`、`SERVED_NAME`、`PREFIX_RETENTION`、`TOOL_PARSER`、`CHAT_TEMPLATE_KWARGS`、`MODEL_LOADER_CONFIG`、`ENABLE_EP`。
- `NPUS`、`CAPTURE_MODE`、`COMPILATION_CONFIG`、`SPEC_TOKENS`、`SPEC_METHOD`、`SPEC_ENFORCE_EAGER`、`EXTRA_PIP_PACKAGES` 仅供脚本使用，不生成参数。
- `compilation-config` 由脚本生成（V2 runner 新字段）：prefill 使用 token 网格 `MAX_NUM_SEQS × (SPEC_TOKENS + 1)`，decode 的 FULL 图使用请求数网格 `1..MAX_NUM_SEQS`；不再手写已弃用的 `cudagraph_capture_sizes`。
- 单实例模式下 `S_*` 覆盖 `COMMON_*`，例如 `S_MAX_NUM_SEQS` 覆盖 `COMMON_MAX_NUM_SEQS`。

建议在启动前使用 `make args` 预览拼装结果。无法识别的变量会作为 `--flag` 传给 vLLM 并导致启动报错。

### 路径约定

- `MODEL_ROOT` 原样挂载到容器内同名路径，`MODEL` 与 `DRAFT` 必须位于其下。
- 仓库以只读方式挂载到容器内 `/opt/vllm`，因此 `@` 参数应写成 `/opt/vllm/hosts/<host>/...`。
- `check.py` 会将容器内 `/opt/vllm/...` 映射回仓库根目录进行存在性校验。

### 切换 vLLM / vllm-ascend 源码分支

当镜像内 `/vllm-workspace/vllm-ascend` 的 commit 与目标分支不一致时，可在 `runtime.env` 中配置：

```bash
VLLM_ASCEND_REPO=https://github.com/YOUR_ACCOUNT/vllm-ascend.git
VLLM_ASCEND_BRANCH=deploy/YOUR_BRANCH
VLLM_ASCEND_FETCH_PROXY=http://YOUR_PROXY:PORT
```

容器启动时会先执行 `git fetch` 与 `checkout`，再 `exec vllm`；未设置时直接使用镜像自带版本。镜像版本与分支不一致的典型症状是 DFlash2 / aclgraph 相关的 `Forward context is not set` 断言。

固定必须生效的补丁分支时，增加 `VLLM_ASCEND_PIN_REQUIRED=1`，fetch 失败将直接退出，避免静默回退到镜像版本。

vLLM 自身支持相同机制，用于验证上游 PR 或本地补丁。镜像内 `/vllm-workspace/vllm` 为 editable install，`__editable__.vllm-0.33.0+empty.pth` 指向该目录，更换源码后无需重新执行 `pip install`：

```bash
VLLM_REPO=https://github.com/YOUR_ACCOUNT/vllm.git
VLLM_BRANCH=fix/YOUR_BRANCH
VLLM_FETCH_PROXY=http://YOUR_PROXY:PORT
```

启动日志会打印 `[vllm] pinned to <branch> @ <sha> (image: <sha>)`。使用前需注意：

- **仅替换 Python 源码。** `csrc/` 与 `vllm/vllm_flash_attn/` 的编译产物由镜像按自带 commit 预编译。若分支修改了这些目录，启动脚本会输出 `WARN: branch differs from the image build ...`，此时必须重建镜像，否则可能出现 import 失败或 kernel 不匹配。
- 镜像内 vLLM 为 shallow clone，脚本使用 `--depth=1` 获取目标分支，不会将完整历史拉入容器。
- 分支的 `pyproject.toml` 版本号不会更新安装元数据（仍为 `0.33.0+empty`）。`vllm_version_is(...)` 等版本判断读取包版本，必要时需通过其他证据确认实际 commit。
- vLLM 应先于 vllm-ascend 切换，两者版本需匹配。vllm-ascend 的 `main` 同时兼容 vLLM main 与 `v0.33.0` tag，切换到其他上游基线时，插件未覆盖的接口可能报错。
- 容器内访问 GitHub 可能被拦截（典型错误为 `OpenSSL SSL_read: SSL_ERROR_SYSCALL`），此时需配置 `VLLM_FETCH_PROXY`（可与 `VLLM_ASCEND_FETCH_PROXY` 相同）。
- fetch 失败默认静默回退到镜像版本。验证分支时建议设置 `VLLM_PIN_REQUIRED=1`（vllm-ascend 对应 `VLLM_ASCEND_PIN_REQUIRED=1`），拉取失败时直接退出。

### 额外 Python 包

镜像中不存在、但运行时需要导入的包，可在 `hosts/<host>/runtime.env` 中按 P/D/S 前缀配置，无需重建镜像：

```bash
# P/D/S 共享
EXTRA_PIP_PACKAGES=xlite==0.2.0rc5
# 仅对 decode 生效（覆盖 COMMON_ 与全局）；prefill 使用 P_，单实例使用 S_
# D_EXTRA_PIP_PACKAGES=xlite==0.2.0rc5
```

容器启动时会在 `exec vllm` 之前将包安装到 `/root/.cache/vllm-ascend/pip/<hash>`（宿主机路径为 `${CACHE_ROOT}/vllm-ascend/pip/<hash>`），并将该目录前置到 `PYTHONPATH`：

- 目录名由 Python 版本、包规格与 `EXTRA_PIP_ARGS` 的哈希生成。相同规格只安装一次，容器重建或重启时直接复用。pip 自身下载缓存不再保留（`--no-cache-dir`），避免与 `CACHE_ROOT` 的权限和生命周期管理冲突。
- 默认使用 `--no-deps`。镜像已提供完整的 vLLM 环境，该选项可避免 pip 重复安装 `torch`、`numpy` 等依赖。若包依赖不在镜像中，需将依赖一并写入列表，或改用自建镜像。
- 内网源通过 `PIP_INDEX_URL`、`PIP_EXTRA_INDEX_URL`、`PIP_TRUSTED_HOST` 配置；需要代理时同时设置 `HTTP_PROXY` 与 `HTTPS_PROXY`。需要修改 pip 行为时设置 `EXTRA_PIP_ARGS`（会替换默认的 `--no-deps`）。
- `make args` 仅打印 `[pip] DRY_RUN: would install: ...`，不会实际安装；首次 `make up` 时才执行安装。P/D 同时启动时使用临时目录与原子 rename，避免并发安装产生不完整目录。
- 包版本应与 vllm-ascend 分支的 requirements 对齐。更换镜像后若出现 ABI 不匹配，可删除 `${CACHE_ROOT}/vllm-ascend/pip` 或更换包规格。
- 无外网环境可将 wheel 放入 `hosts/<host>/`（仓库以只读方式挂载到 `/opt/vllm`），并将 `EXTRA_PIP_PACKAGES` 写为容器内路径，例如 `/opt/vllm/hosts/<host>/xlite-0.2.0rc5-cp312-cp312-manylinux2014_aarch64.whl`。

### additional-config 叠加

`P_/D_/S_ADDITIONAL_CONFIG` 支持单个 `@file`，也支持逗号分隔的多个 JSON 文件。多个文件按顺序进行深层合并：对象递归合并，数组与标量由后者覆盖前者。

```bash
P_ADDITIONAL_CONFIG=@/opt/vllm/hosts/<host>/p-additional.json,@/opt/vllm/hosts/<host>/xlite.json
```

可将实验特性配置单独放在 `xlite.json` 中，无需修改基础模板。`make init` 会生成默认关闭的 `hosts/<host>/xlite.json`；启用时将 `enabled` 改为 `true`，并将路径接入对应的 `*_ADDITIONAL_CONFIG`。以 XliteGraph 为例：

```json
{
  "xlite_graph_config": {
    "enabled": true,
    "full_mode": false
  }
}
```

`full_mode=false` 表示 decode-only，为默认推荐值。`full_mode=true` 时 vllm-ascend 会关闭 ACLGraph，文档建议同时添加 `--enforce-eager`（配置投机解码时按对应文档处理）。Xlite 支持的模型、`block_size` 与并发约束参见 vllm-ascend 的 `graph_mode` 文档。

Xlite 适配器按模型 `config.json` 的 `architectures` 注册。启用前需确认目标架构在支持列表中，否则建模型时报 `... not supported!`。

### KV 连接器选择

PD 模式建议使用 `MooncakeConnectorV2`（`kv-p.json` / `kv-d.json` 的第一个子连接器）：

- V2 默认使用 pull 模式（`use_layerwise=false`）。启动日志会打印 `MooncakeConnector is setting the KV cache layout to HND for direct D2D transfer` 与 `Using LBHNC KV cache layout`；decode 仍可使用 `FULL_DECODE_ONLY`。
- 端口分配：worker 握手占用 `[kv_port, kv_port + TP×DP×PP×PCP)`，另有一个 scheduler control port（`kv_port + max_device_id + dp_index`）。TP4 时 P 为 `28000-28004`，D 为 `28100-28104`。
- V1 在 hybrid + DFlash2（draft 为 sliding-window 组）以及长 prompt 场景下可能触发 `Insufficient remote KV blocks for PD transfer`，新部署建议直接使用 V2。
- 切换连接器会改变 KV 物理布局，必须从空池开始。`make down` 会删除 `/dev/shm` 中的 memcache 段，不应复用旧池对象。

## 单实例部署

`compose.yaml` 中的 `single` 服务位于 `profiles: ["single"]` 下，`STACK_MODE=single` 时激活。PD 相关的 `kv-master` / `kv-meta` / `prefill` / `decode` / `router` 位于 `profiles: ["pd"]` 下，不会启动。

### 切换步骤

```bash
make init HOST=node1 MODE=single
# 编辑 hosts/node1/.env、runtime.env、host.yaml
make check HOST=node1
make args HOST=node1      # 自动选择 single 服务
make up HOST=node1        # 大模型可增加 UP_TIMEOUT=3600
```

将已有 PD 主机切换为单实例时，先将 `STACK_MODE` 改为 `single`，再从 `hosts/.env.example` 补充 `S_*` 段（`check.py` 会按模式检查必填键），然后依次执行 `make down` 与 `make up`，避免旧 P/D 容器继续占用设备。

### 与 PD 模式的差异

| 项目 | PD 模式 | 单实例模式 |
|---|---|---|
| 入口 | `router:8080` | `single:8080`（由 `S_PORT` 决定；不启动 router，不会冲突） |
| 推理进程 | prefill + decode | 单个 vLLM 进程（prefill/decode 聚合） |
| KV 基础设施 | Mooncake + MemCache | 可选：MemCache MetaService（`kv_both`） |
| NPU | P/D 各一组 | `S_NPUS` 指定，通常为 8 卡 |
| 参数前缀 | `P_` / `D_` | `S_`（覆盖 `COMMON_`） |

### 参考配置：Qwen3.8-Flash-Next（8×32GB）

Qwen3.8-Flash-Next 由 125B 骨干与 51B Engram（PLE）表组成，单实例 TP8 才能容纳，因此不适合 1P1D。以下配置以 `Eco-Tech/Qwen3.8-Flash-Next-w4a8` 为例。

资源估算：

- 完整 checkpoint 约 180.9 GiB。
- Engram/PLE 在该 checkpoint 中为 BF16（128 个 shard × `[2,500,012, 160]`），约 95.4 GiB。
- 扣除 Engram 后的骨干、vision 与 MTP 约 85.5 GiB。

PD 分离要求 P 与 D 各自加载一份完整骨干，并各保留一份 Engram。4+4 分卡时每侧仅有 128 GB 显存，扣除约 91.8 GB 权重后仅剩约 36 GB 用于 KV、激活与计算图；宿主机内存也需准备两份约 95.4 GiB。因此 32G×8 环境建议使用单实例 TP8；如需 PD，至少准备两台 8 卡机器。

```bash
# hosts/node1/.env
STACK_MODE=single
VLLM_IMAGE=quay.io/ascend/vllm-ascend:v0.30.0-a2

MODEL=/data/modelscope/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8
# 使用 DFlash2 外部 draft；改用模型自带 MTP 时设置 DRAFT=、SPEC_METHOD=qwen3_5_mtp、SPEC_TOKENS=3
DRAFT=/data/modelscope/models/incoai/Qwen3.8-Flash-Next-DFlash2
SPEC_TOKENS=6
SPEC_METHOD=dflash
SPEC_ENFORCE_EAGER=false

COMMON_SERVED_NAME=qfn
COMMON_TP=8
COMMON_ENABLE_EP=true
COMMON_MAX_MODEL_LEN=262144
COMMON_ENABLE_PREFIX_CACHING=true
COMMON_ASYNC_SCHEDULING=true
COMMON_ENABLE_AUTO_TOOL_CHOICE=true
COMMON_TOOL_PARSER=qwen3_xml
COMMON_REASONING_PARSER=qwen3
COMMON_QUANTIZATION=ascend
# 留空表示不传 --prefix-cache-retention-interval
COMMON_PREFIX_RETENTION=

S_PORT=8080
S_NPUS=0,1,2,3,4,5,6,7
S_GPU_MEMORY_UTILIZATION=0.93
S_MAX_NUM_SEQS=32
S_MAX_NUM_BATCHED_TOKENS=4096
S_CAPTURE_MODE=FULL_DECODE_ONLY
S_MAMBA_CACHE_MODE=align
S_TRUST_REMOTE_CODE=true
S_ADDITIONAL_CONFIG=@/opt/vllm/hosts/node1/s-additional.json
S_ENGRAM_CONFIG=@/opt/vllm/hosts/node1/engram.json
# MemCache KV 池（AscendStoreConnector kv_both）；不使用池时置空
S_KV_TRANSFER_CONFIG=@/opt/vllm/hosts/node1/kv-single.json
MMC_SHM_SIZE=640g
HEALTH_MAX_WAIT=60m
STOP_GRACE=180s
```

`runtime.env` 建议补充以下配置，以保证模型加载期间健康检查有足够时间：

```bash
VLLM_ENGINE_READY_TIMEOUT_S=4800
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
```

注意事项：

- **Engram/PLE**：`S_ENGRAM_CONFIG` 默认指向 `engram.json`，内容为 `{"cpu_offload": true, "dp_shared_memory": false}`。该 w4a8 checkpoint 的 PLE 为 BF16，约 95.4 GiB（51 GB 为 FP8 版本的大小）。`cpu_offload=true` 会将其固定在宿主内存，建议至少准备 128 GB 内存并保留运行余量。不要设置 `cpu_offload=false`，NPU 显存无法容纳。PD 模式下每个进程各占一份，宿主机内存需按两份估算。宿主内存不足时，Ascend 侧暂无官方 `disk_offload` 方案，只能改用 PLE 更小的权重版本。
- **投机解码**：默认使用 DFlash2 外部 draft（`SPEC_METHOD=dflash`，`SPEC_TOKENS=6`），脚本会生成 `--speculative-config '{"method":"dflash","model":"...","num_speculative_tokens":6}'`。使用模型自带 MTP 头时，将 `DRAFT` 置空，并设置 `SPEC_METHOD=qwen3_5_mtp`、`SPEC_TOKENS=3`。`SPEC_METHOD=dflash` 且 `DRAFT` 为空时，`make args` 会直接报错。
- **上下文长度**：`COMMON_MAX_MODEL_LEN=262144` 为模型原生上限，无需 YaRN。8 卡显存紧张时，优先降低 `S_MAX_NUM_SEQS`，再考虑缩短上下文。
- **前缀缓存**：在 Qwen3.8-Flash-Next 上仍属实验特性。启用 `--enable-prefix-caching` 时必须同时设置 `--mamba-cache-mode align`，并按照实际上下文长度与并发重新验证 NPU 显存。
- **additional-config**：`s-additional.json.example` 提供 A2/A3 单实例模板（shared expert DP、FlashComm1、CPU 绑定、关闭 fused MC2 等）。A3 可将 `enable_static_kernel` 改为 `true`。当前 vLLM 0.32 的 Qwen4Exp HC 不支持 sequence-parallel MoE，而 Ascend 上的 `enable_flashcomm1` 即 SP MoE 开关；`TP8 + EP` 时必须保持 `enable_flashcomm1: false`，否则会报 `Qwen4Exp HC does not support sequence-parallel MoE`。
- **KV 池**：`S_KV_TRANSFER_CONFIG` 指向 `kv-single.json`，采用官方 KV Cache Pool 的 PD-Mixed 用法：`AscendStoreConnector` + `kv_role=kv_both` + `backend=memcache`。单实例模式会额外启动 `kv-meta`（MetaService），`mmc-local.conf` 的 `world_size` 不应小于 TP，池大小约为 `rank 数 × dram.size`（例如 8 × 64GB = 512GB）。不需要池时将 `S_KV_TRANSFER_CONFIG` 置空。
- **/dev/shm**：单实例模式同样使用 `mmc-shm`。启用 KV 池时需按池大小预留容量（例如 512GB 池配 `MMC_SHM_SIZE=640g`）；不启用池时约 `128g` 即可。tmpfs 按实际写入计费，上限较大不会立即占用内存。
- **A2 上的 Union GBSA**：部分 vllm-ascend 版本将 Qwen4Exp prefill 切换到 Union GBSA，依赖 `QsaUnionInputs` 算子。该算子仅注册于 `ascend950` / `ascend910_93`，A2（`ascend910b`）镜像中不可用，会报 `aclnnQsaUnionInputs or aclnnQsaUnionInputsGetWorkspaceSize not in libopapi.so`。A2 环境需在 additional-config 中设置 `"enable_qsa_union_prefill": false`，并使用包含对应修复的 vllm-ascend 分支；A3/A5 可保持默认。
- **DFlash2**：A2 环境需谨慎使用。文档推荐的 `num_speculative_tokens=6/8` 可能触发上游 QSA ring 断言（capacity 12 无法整除 block 512），只能降至 4；实测 K=4 相比 MTP 慢 21%–32%。A2 环境建议保持 `DRAFT=`、`SPEC_METHOD=qwen3_5_mtp`、`SPEC_TOKENS=3`。
- **镜像与版本**：Qwen3.8-Flash-Next 需要 vllm-ascend `v0.26.0rc` 以上，推荐 `v0.32.0rc`。不要使用运行 Qwen3.6/3.8-27B 的旧镜像直接启动。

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

## 性能诊断

性能分析通常需要回答三个问题：吞吐量、单步耗时、计算图是否命中。`make perf` 为这三个问题提供统一入口，依赖宿主机 `python3` 与 `requests`，无需在容器内安装额外组件。

### 指标采集

```bash
# 单流解码速度：TTFT / TPOT / ITL
make perf HOST=node1 ARGS="bench --input-len 1024 --output-len 128 --concurrency 1 --num-prompts 8"
# 总吞吐：并发放大
make perf HOST=node1 ARGS="bench --input-len 1024 --output-len 128 --concurrency 8 --num-prompts 32"
```

`/health` 通过并不表示引擎已完成预热。首次请求可能触发 JIT 编译与建图，长 prompt 的 TTFT 可能达到 1–2 分钟。`bench` / `sweep` / `profile` 默认先执行 warmup（8192 与 1024 两种输入长度，内容带随机 tag，避免命中正式压测的前缀缓存）。可通过 `WARMUP_LENS=4096,1024` 调整，或设置 `NO_WARMUP=1` 跳过。也可单独执行 `make perf HOST=node1 ARGS=warmup`。

输出包括 `ttft_ms_p50/p90`、`tpot_ms_p50/p90`（每 token 平均间隔）、`chunk_ms_p50`（SSE chunk 间隔，即一个引擎 step 的耗时）、`tokens_per_chunk`（单步输出 token 数，等于投机解码的平均接受长度）、`output_tokens_per_s` 与 `decode_tokens_per_s_per_seq`。所有请求均带 `ignore_eos`，输出长度固定，便于横向比较。

token 数取自服务端 `usage.completion_tokens`，而非 chunk 数。启用投机解码后，一个 chunk 可能包含多个 token，按 chunk 数计算会显著低估吞吐。

### 图覆盖与单步耗时

在 `.env` 中增加以下参数，并重建服务：

| 变量 | 参数 | 作用 |
|---|---|---|
| `COMMON_CUDAGRAPH_METRICS=true` | `--cudagraph-metrics` | 每个日志周期报告解码实际命中的 cudagraph 档位；未命中时退回 eager/piecewise，性能明显下降 |
| `COMMON_PER_REQUEST_SPEC_DECODE_METRICS=summary` | `--per-request-spec-decode-metrics summary` | 输出每请求的投机接受情况 |
| `COMMON_ENABLE_LOGGING_ITERATION_DETAILS=true` | `--enable-logging-iteration-details` | 输出每步的 ctx/gen 请求数、token 数与 `elapsed_ms`，用于区分引擎空转与模型计算慢 |

服务端每 10 秒输出的 stats 行包含 `Speculative metrics: Draft acceptance rate` 与 `Running/Waiting`。可使用 `make perf HOST=node1 ARGS=logstats` 实时查看。

### 算子级 trace

```bash
cp hosts/profiler.json.example hosts/node1/profiler.json
# hosts/node1/.env
S_PROFILER_CONFIG=@/opt/vllm/hosts/node1/profiler.json
make up-service HOST=node1 SERVICE=single     # --profiler-config 仅在重建后生效

make perf HOST=node1 ARGS="profile --input-len 256 --output-len 32 --concurrency 1 --num-prompts 4"
```

`profile` 会依次执行 `POST /start_profile`、固定负载、`POST /stop_profile`，trace 写入 `torch_profiler_dir`（默认 `/root/.cache/vllm-profiles`，宿主机为 `${CACHE_ROOT}/vllm-profiles`）。每个 rank 一个目录，包含 CPU 与 NPU 活动、aclnn 算子名与耗时，以及 HCCL 通信算子。脚本随后通过 `scripts/trace_top.py` 按总耗时排序本次 trace 的 top-N 算子，并汇总集合通信占比。查看其他 rank 时可手动执行 `python3 scripts/trace_top.py <trace 目录> --top 30`。

注意事项：

- `--profiler-config` 仅安装 profiler，未调用 `/start_profile` 时没有额外开销，可长期保留。
- trace 期间时序会失真，仅用于定位热点，不应使用该时段的吞吐数据。
- 与 `additional_config.msmonitor_use_daemon` 互斥。
- Ascend 上 `torch_profiler_with_stack` 开销较大，`profiler.json.example` 中默认关闭。

### 现场取证

```bash
make perf HOST=node1 ARGS=collect      # 输出到 perf-reports/<ts>/
```

该命令采集启动参数、环境变量、vllm 与 vllm-ascend 的 commit、`/metrics` 关键指标、warning 汇总、stats 尾部与 `npu-smi` 利用率，用于判断瓶颈位于通信、计算图命中、主机侧同步还是算子本身。启动日志中的 `Available KV cache memory: X GiB` 决定并发上限，与单步延迟是两个独立指标，应同时记录。

## 启动与关闭语义

- 引擎服务（prefill / decode / single）使用 `restart: "no"`，崩溃后停止，不会无限重启；需要开机自启时使用 `systemd/vllm-stack@.service`。
- 基础设施与 router 使用 `restart: unless-stopped`，可在秒级启动并独立重启。单实例模式不启动 router 与 Mooncake master；启用 KV 池时仍启动 `kv-meta`。
- 引擎脚本以 `exec vllm serve ...` 结尾，容器 `PID 1` 即 vLLM，`docker stop` 的信号直接发送给该进程。
- `stop_grace_period` 不应小于 vLLM 的退出时间，默认 120 秒。
- 健康检查：
  - `prefill` / `decode`：`curl 127.0.0.1:<port>/health`
  - `single`：`curl 127.0.0.1:${S_PORT}/health`
  - `start_interval: 2s`：端口就绪后立即转为健康，`start_period` 仅作为告警上限。
  - `router` 通过 `depends_on: condition: service_healthy` 等待两个引擎。

## 关键约束

1. **KV 池依赖共享的 `/dev/shm`**
   `compose.yaml` 声明 tmpfs 卷 `mmc-shm`，同时挂载到 prefill 与 decode 的 `/dev/shm`。若 P/D 使用独立的 `/dev/shm`，decode 无法命中 prefill 写入池中的 segment。池大小等于 rank 数 × `mmc-local.conf` 中的 `dram.size`，`MMC_SHM_SIZE` 需留出余量。单实例启用 KV 池时同理：8 卡 TP8 即 8 × `dram.size`。

2. **设备节点按服务划分**
   `hosts/<host>/host.yaml` 仅包含列表型硬件差异（`/dev/davinci*` 等）。prefill 与 decode 分别映射各自的卡，二者均保留 `davinci_manager`、`devmm_svm`、`hisi_hdc`；单实例模式使用同一文件中的 `single:` 映射全部 8 卡。
   映射子集时，`P_NPUS` / `D_NPUS` / `S_NPUS` 必须填写**容器内逻辑编号**（通常为 `0,1,2,3` 或 `0..7`），物理卡由 `devices:` 决定。填写物理编号会导致 `ASCEND_RT_VISIBLE_DEVICES ... invalid / aclInit 107001`。

3. **单机使用 `network_mode: host`**
   容器直接使用宿主网络，端口不能重复；监听地址由 `BIND_IP` 决定。

4. **router 与 KV 连接器**
   使用 `--kv-connector mooncake` 时，`--prefill <url> <port>` 的第二个参数为 bootstrap 端口。部分传输后端（例如 memfabric）握手语义不同，可将其设为 `none`，使 router 直接使用 prefill 响应中的 `kv_transfer_params`。

5. **不要提交真实配置**
   `hosts/*`、`versions.env`、`*.secret.env` 已在 `.gitignore` 中。`git add -f` 会绕过忽略规则，应避免误用。

6. **单实例的 Engram/PLE 占用宿主内存**
   Qwen3.8-Flash-Next 的 51B n-gram 表在该 w4a8 checkpoint 中为 BF16，约 95.4 GiB，通过 `--engram-config '{"cpu_offload":true}'` 放在宿主内存。机器至少需预留 95.4 GiB 加运行余量（建议 128 GB 以上）。`/dev/shm` 与宿主内存是独立的资源，不应相互挤占。单实例启动后 CPU 内存明显上涨属于正常现象。

7. **static kernel 编译缓存必须挂载**
   `torch_npu` 将 static kernel 的 dump/编译产物与 `static_kernel_cache` 放在 `<cwd>/static_kernel_compile_outputs`。容器默认 cwd 为 `/workspace`，未挂载时每次 `down/up` 都会重新编译。`compose.yaml` 固定 `working_dir: /workspace`，并将 `${STATIC_KERNEL_CACHE_DIR:-${CACHE_ROOT}/static-kernel}` 挂载到该路径；在相同 CANN、设备与算子图下，重启会直接复用缓存 run 包。更换镜像/CANN 版本或算子图变化导致 cache key 变化时会自动 miss；需要强制重编时清空该目录。
   Super kernel 不单独落盘，它与 static kernel 属于同一次 `op_compiler` 调用（`--enable_super_kernel`），产物位于同一 `result_root`，配置也参与 cache key。因此同一挂载同时覆盖两者。只写 `enable_static_kernel=true` 而不写 `enable_super_kernel` 时，vllm-ascend 默认也会打开 super kernel；需显式写 `false` 才能保持关闭。

8. **`/dev/shm` 必须为 P/D 共享卷，不能使用 `shm_size` 隔离**
   MemCache 的 `host_shm` 协议让 decode 的 rank 直接 mmap prefill rank0 创建的 `/dev/shm/memfabric_hybrid_0`；按容器隔离会报 `Imported shm file not ready ... /dev/shm/memfabric_hybrid_0`。此外，PreemptOffload 每个 rank 会创建 `cpu_bytes_to_use_per_rank` 大小的文件，进程退出时不会 unlink，多次重启可能写满卷。因此 `make down` 使用 `docker compose down --volumes` 连带删除该 tmpfs 卷；配置变更应执行完整的 down/up，避免长期只重启单个引擎。

9. **其他热启动缓存**
   `${CACHE_ROOT}` 已挂载到 `/root/.cache`，vLLM 的 graph compile cache（`vllm/torch_compile_cache`）、`torch_extensions`、HuggingFace 等均在此复用。`engine/common.sh` 还将两个默认位于挂载点之外的缓存重定向到该目录：
   - `TRITON_CACHE_DIR`：默认 `~/.triton/cache`（Qwen4 线性注意力等自定义 kernel 会写入），改为 `/root/.cache/triton`。
   - `TIKTOKEN_CACHE_DIR`：默认 `/tmp/data-gym-cache`（tokenizer BPE），改为 `/root/.cache/tiktoken`。

   `/workspace/runtime` 与 `/workspace/static_kernel_install` 属于运行期状态或已安装 kernel，不是可复用缓存，不应挂载。`VLLM_RPC_BASE_PATH`、`vllm_dist_*` 等进程间 IPC 也不应持久化。

## 推送前检查

```bash
# 1. 确认没有主机配置被跟踪
git ls-files | grep -E '^hosts/[^/]+/' && echo "存在被跟踪的主机配置"

# 2. 扫描可能的敏感信息（按需补充关键字）
git grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}|/home/|/data/|secret|password' -- . ':!README.md'

# 3. 确认 versions.env 未被跟踪
git ls-files | grep -x versions.env && echo "versions.env 被跟踪"
```

若敏感信息已进入历史提交，仅删除文件不足以清除，需要改写历史后再推送。

## 性能基线

以下数据为一次参考测量，用于在更换镜像或调整配置后判断性能是否发生明显变化。实际结果会随硬件、镜像与参数变化。测量条件：镜像 `ascendai/vllm-ascend:v0.32.0rc1-openeuler`，TP8 + EP8 + DP1，`max_model_len=262144`，`block-size=512`，`max_num_seqs=32`，`max_num_batched_tokens=8192`，`FULL_DECODE_ONLY` + `npugraph_ex`，MTP `num_speculative_tokens=3`，KV 池为 `memcache`。所有数据均在 `perf.sh` 预热之后测得。

解码（1024 prompt / 128 输出，`make perf ARGS=sweep`）：

| 并发 | 总吞吐 | 单流 | TTFT p50 | TPOT p50 | 每步耗时 | 每步 token |
|---|---|---|---|---|---|---|
| 1 | 27 | 54.6 tok/s | 1.01 s | 18.3 ms | 52.7 ms | 2.63 |
| 8 | 156 | 26.6 | 1.55 s | 37.7 ms | 59.9 ms | 2.72 |
| 32 | 314 | 15.6 | 4.21 s | 64.1 ms | 87.2 ms | 2.76 |

`max_num_seqs=32` 为并发上限。每步 token 数即 MTP 的平均接受长度（草稿接受率约 0.55–0.6）。

TTFT / prefill（c=1）：固定开销约 0.8 s，之后约为 **62k tok/s** 的 prefill 速率。

| prompt | TTFT p50 |
|---|---|
| 1k | 1.01 s |
| 8k | 0.88 s |
| 32k | 1.28 s |

长上下文场景（20k–100k）的 TTFT 主要受固定开销与 prefill 速率影响。调整 `max_num_batched_tokens` 对体感改善有限。

单步 53 ms 的构成（`profile` 抓取 decode-only trace，100 step，rank0）：AI Core 算子 35 ms + HCCL 14 ms，设备利用率 97%（非空转）。其中 `MatMulV2` 每步 484 次、平均 16 µs；MoE 6.3 ms；索引搬运类算子（Slice/Cast/Index/IndexCheck）3.8 ms。

`enable_flashcomm1`（SP MoE）开关在测试中处于噪声范围：c=1 开启快 14%，c=8 关闭快 17%，c=32 开启快 8%。关闭后每步慢 8%–13%（SP 确实减少每卡计算），但每步 token 数多 6%–14%（SP 切分影响 MTP 接受长度），两者相互抵消。性能持平的情况下建议保持 `false`：上游 `vllm/models/qwen4_exp/amd/model.py` 对 HC+SP 直接抛出 `NotImplementedError`。

## 故障排查

| 现象 | 排查方向 |
|---|---|
| `make check` 报端口重复 | PD 模式检查 `P_PORT` / `D_PORT` / `ROUTER_PORT` / `METRICS_PORT`；单实例检查 `S_PORT` |
| 容器启动但 `/health` 一直不通 | 执行 `make logs`；检查模型路径、显存利用率与 capture 配置 |
| router 未启动 | router 依赖两个引擎 healthy；先检查 `make ps` 与引擎日志 |
| 单实例启动后内存大幅上涨 | Engram/PLE 处于 CPU offload，该 w4a8 checkpoint 的 BF16 表约 95.4 GiB，宿主内存至少 128 GB；使用 `free -h` 确认未触发 OOM |
| 单实例报 `SPEC_METHOD=dflash 需要 DRAFT` | 使用模型自带 MTP 时改为 `SPEC_METHOD=qwen3_5_mtp`，并将 `DRAFT` 置空 |
| 单实例 KV 池未生效 | 确认 `S_KV_TRANSFER_CONFIG` 非空、`kv-meta` 健康、`mmc-local.conf` 的 `world_size` ≥ TP |
| decode 的池命中率始终为 0 | 确认 `mmc-shm` 同时挂载到 P/D，且 `kv-meta` 只有一份 |
| `docker compose config` 报项目名非法 | 主机名包含点号时使用 Makefile 封装，不要手动指定 `-p` |
| 长 prompt 并发上不去 | 检查 decode 的 `vllm:kv_cache_usage_perc` 与 `request_queue_time_seconds` |
| 启动正常，首条长请求报 `aclnnQsaUnionInputs ... not in libopapi.so` | A2 镜像缺少 Union GBSA 算子：在 additional-config 中设置 `"enable_qsa_union_prefill": false`，并使用包含对应修复的 vllm-ascend 分支 |
| 引擎日志反复出现 `Trying to connect to 127.0.0.1:6000 ... errno:111` / `[RECOVER] attempt N/5` | KV 池的 MemCache config store 未运行：通常是 `down` 后仅用 `up-service --no-deps` 重建引擎，`kv-meta` 未恢复。使用 `make up HOST=...` 拉起完整栈 |
| 首次请求 TTFT 为 1–2 分钟，之后恢复正常 | 引擎的 JIT 与建图尚未预热，先执行 `make perf HOST=... ARGS=warmup` |

## 已知限制

- 覆盖单机 1P1D 与单机单实例，不涉及多机调度与 Kubernetes。
- 面向 Ascend（`--quantization ascend`、`davinci*`、HCCL、Mooncake/AscendStore），不是跨加速器的通用部署方案。
- `vllm-router` 0.1.17 的 Mooncake 模式要求 prefill 在 8998 提供 `/query` bootstrap，而 vllm-ascend 的 `MooncakeConnectorV1` 不提供该接口。因此默认使用 `shim/pd_proxy.py` 进行 PD 编排；`router/Dockerfile` 保留给后续兼容版本。
- 单实例模式不启动 router，健康检查、端口与超时均直接作用于 `single`；PD 专用的 `P_*` / `D_*` 配置会被忽略，`check.py` 也不会要求这些配置。
- 通过 router 访问 Anthropic `/v1/messages` 的组合尚未在本骨架中验证，需要时请单独测试。
- 在部分 vllm-ascend 基线上，Qwen4Exp 的 token 级 prefill 图（`P_CAPTURE_MODE=PIECEWISE`）存在 capture/replay 几何不一致问题，可能导致 QSA/GBSA 元数据错位与输出异常。默认已改为 `P_CAPTURE_MODE=NONE`；如需启用，应在目标镜像上单独验证。
- `enable_flashcomm1=true`（SP-MoE）已在 Qwen4-35B-A3B / 8×A2 / TP4+EP4 / MTP K=3 上验证，但需配合 `P_CAPTURE_MODE=NONE`，否则可能被上述 prefill 图问题掩盖。
- 项目使用 MIT License，详见 `LICENSE`。

## 设计取舍

- **一个进程一个容器**：避免 shell supervisor 吞掉信号、退出码不可见以及重启策略失控。
- **参数来自环境变量**：新增 vLLM 参数只需修改 `.env`，无需改动脚本；仅无法推导的参数进入映射表。
- **真实配置不进入 Git**：仓库仅保留模板与逻辑，避免将地址、路径与密钥写入公开历史。
- **不进行跨硬件抽象**：设备节点、连接器与镜像本身具有平台特性，过度抽象会增加排错难度。
- **PD 编排使用 shim 而非 vllm-router**：后者的 Mooncake 实现与 vllm-ascend 连接器不兼容；shim 直接使用 prefill 响应中的 `kv_transfer_params`，行为可预测。
- **单实例与 PD 共用一套编排**：通过 compose profile 切换，避免维护两份 compose；参数仍遵循 `COMMON_` / `S_` 约定，单实例无需额外的启动脚本分支。
