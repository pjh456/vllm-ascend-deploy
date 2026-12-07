# vLLM Ascend 单机部署骨架（1P1D / 单实例）

基于 Docker Compose 的 vLLM Ascend 单机部署模板，支持两种模式：

- **pd（默认）**：Prefill / Decode 分离（1P1D），带 PD shim 与 Mooncake/MemCache 三级 KV 池
- **single**：单实例聚合，prefill 与 decode 在同一个 vLLM 进程内，直接暴露 OpenAI 兼容 API；适合放不进 1P1D 的模型（例如 Qwen3.8-Flash-Next）

目标不是"一套能跑所有硬件的通用部署"，而是把单机部署里最容易出错的部分固化成可复用的骨架：

- 每个进程一个容器，`PID 1` 就是 vLLM，信号直传，没有 bash supervisor
- 参数由环境变量按命名约定自动拼装，脚本里没有一长串 `--flag`
- 健康检查是事件驱动的（`start_interval` + `depends_on: service_healthy`），不靠写死等待时间
- 主机特有的配置（IP、网卡、设备节点、模型路径、池大小）集中在一个被 git 忽略的目录里

## 架构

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

- **prefill** 只做 prefill，返回 `kv_transfer_params`
- **decode** 拉取 KV 后逐 token 生成
- **router** 负责把一次客户端请求拆成 P → D 两跳，并做重试与熔断
- **kv-master / kv-meta** 是 KV 传输与池的元数据基础设施，独立于引擎生命周期

`STACK_MODE=single` 时只启动一个引擎，没有 router、没有 KV 元数据服务：

```
                 client (OpenAI 兼容协议)
                              │
                              ▼
                 ┌────────────────────────────┐
                 │ single :8080               │  一个 vLLM 进程
                 │ NPU 0-7, TP8               │  prefill + decode 聚合
                 └────────────────────────────┘
```

单实例模式不启动 Mooncake master 与 PD shim 容器；启用 KV 池时会启动 MemCache MetaService（`kv-meta`）。`/dev/shm` 仍由 `mmc-shm` 提供（tmpfs 上限由 `MMC_SHM_SIZE` 控制，按实际需要写即可）。

## 前置条件

- 单机 Ascend 910B（8 卡），CANN / driver 已正确安装，`npu-smi info` 正常
- Docker Engine 与 Compose v2.20+（需要 `start_interval`、`depends_on: service_healthy`）
- vLLM Ascend 镜像（例如 `ascendai/vllm-ascend`，版本写进 `versions.env`）
- vLLM Router 镜像（本项目提供 `router/Dockerfile`，需本地构建）
- 模型权重；如果使用投机解码，还需要对应的 draft 模型

## 快速开始

```bash
git clone REPO_URL vllm-ascend-deploy
cd vllm-ascend-deploy

# 1. 生成主机配置（会被 .gitignore 忽略）
make init HOST=node1              # PD 模式
make init HOST=node1 MODE=single  # 单实例模式

# 2. 填写 hosts/<host>/ 下的配置
#    .env / runtime.env / host.yaml / mooncake.json
#    kv-p.json / kv-d.json / p-additional.json / d-additional.json
#    单实例还要看 s-additional.json / engram.json
#    要叠加 XliteGraph 等额外配置时看 xlite.json（见「additional-config 叠加」）
#    mmc-local.conf / mmc-meta.conf

# 3. router 使用 shim（复用 vllm 镜像，无需额外构建）

# 4. 校验配置
make check HOST=node1

# 5. 预览最终启动参数（不启动推理）
#    pd 模式默认看 prefill，single 模式默认看 single
make args HOST=node1
make args HOST=node1 SERVICE=decode

# 6. 启动
make up HOST=node1

# 7. 查看状态
make ps HOST=node1
make logs HOST=node1
```

`make up` 会按 `STACK_MODE` 启动对应 profile：PD 模式等 prefill / decode 的 `/health` 都通过后才启动 router，最多等待 30 分钟；单实例模式只等 `single` 的 `/health`。

### PD proxy 实现（ROUTER_IMPL）

`router` 支持两种 PD proxy，由 `hosts/<host>/.env` 的 `ROUTER_IMPL` 选择：

| 值 | 实现 | 流程 | 适用 |
|---|---|---|---|
| `pd`（默认） | `shim/pd_proxy.py` | P 先 prefill，D 再按 `kv_transfer_params` 拉 KV | Mooncake pull、现有稳定路径 |
| `layerwise` | `shim/load_balance_proxy_layerwise_server_example.py` | D 先分配 block，经 proxy `/v1/metaserver` 把目的参数交给 P，P 按层 push | Mooncake V2 `use_layerwise`、AscendStore layerwise |

切到 `layerwise` 时必须同时满足：

1. `kv-p.json` / `kv-d.json` 的 Mooncake 子 connector 设 `"use_layerwise": true`；
2. AscendStore 若要开共享 buffer（`use_layerwise` + `layerwise_num_shared_buffers`），依赖上面的 push 提供 slot-release fence；
3. `make check` 会把这三者做一致性校验，缺一项直接报错。

`layerwise` 是官方实验路径（D-first），主要差异是控制流反转和 `/v1/metaserver`；仓库内的副本补了 `/v1/models` 透传，其余逻辑与官方示例一致。

## 目录结构

```
.
├── compose.yaml                 # 服务编排，全部使用 ${VAR}
├── Makefile                     # init / check / args / up / down / logs
├── versions.env.example         # 镜像与组件版本（复制为 versions.env）
├── env/
│   └── common.env               # 与加速器无关的通用环境变量（提交）
├── engine/
│   ├── common.sh                # 派生值、库路径、补装额外包、capture 计算
│   ├── build_args.sh            # 环境变量 -> vLLM CLI 参数
│   ├── prefill.sh               # PD 模式：exec vllm serve
│   ├── decode.sh                # PD 模式：exec vllm serve
│   └── single.sh                # 单实例模式：exec vllm serve
├── shim/
│   ├── pd_proxy.py              # P-first PD proxy（ROUTER_IMPL=pd）
│   ├── load_balance_proxy_layerwise_server_example.py
│   │                            # D-first layerwise proxy（ROUTER_IMPL=layerwise）
│   └── router_entry.py          # 按 ROUTER_IMPL 选择 proxy 并翻译参数
├── router/
│   └── Dockerfile               # 可选：vllm-router 镜像（当前未使用）
├── scripts/
│   ├── init.sh                  # 生成 hosts/<host>/ 模板
│   └── check.py                 # 配置自检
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

**仓库里只有 `*.example`**。真实的 `hosts/<host>/` 和 `versions.env` 由 `make init` 生成并被忽略，不会进入 git。

## 配置体系

### 三层环境变量

`compose.yaml` 对引擎服务按顺序注入三个文件，后者覆盖前者：

| 文件 | 内容 | 是否提交 |
|---|---|---|
| `env/common.env` | 与加速器无关的通用变量（`OMP_*`、`PYTHONHASHSEED`） | 是 |
| `hosts/<host>/runtime.env` | 加速器/镜像相关（`HCCL_*`、`ASCEND_*`、`PYTORCH_NPU_ALLOC_CONF`） | 否 |
| `hosts/<host>/.env` | IP、网卡、端口、模型路径、引擎参数、KV 连接器 | 否 |

`HCCL_IF_IP`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`、`HCCL_SOCKET_IFNAME` 由 `BIND_IP` / `NIC` 在 `engine/common.sh` 里派生，不需要重复配置。

如果镜像内 `/vllm-workspace/vllm-ascend` 的 commit 与你要用的 fork 分支不一致，在 `runtime.env` 里设置：

```bash
VLLM_ASCEND_REPO=https://github.com/YOUR_ACCOUNT/vllm-ascend.git
VLLM_ASCEND_BRANCH=deploy/YOUR_BRANCH
VLLM_ASCEND_FETCH_PROXY=http://YOUR_PROXY:PORT
```

容器启动时会先 `git fetch` + `checkout` 再 `exec vllm`；不设置则直接使用镜像自带版本。镜像版本与分支不一致的典型症状是 DFlash2 / aclgraph 相关的 `Forward context is not set` 断言。

固定一个“必须生效”的补丁分支时，再加 `VLLM_ASCEND_PIN_REQUIRED=1`，fetch 失败直接退出，避免静默跑回镜像版本。

当前 1.2 固定的是 `deploy/vllm034-261129`（基线与镜像 commit `f6be13ce9` 一致，只多一个 Python 补丁）：

- `e4bf195`：`_process_async_load_request()` 漏传 `skip_save`。decode（`kv_consumer`）+ `enable_lookup` 首次命中 KV 池时，该函数会为“本步没被调度的请求”造出一个 save job，而 Core 没有对应 block table，`_apply_current_save_block_ids()` 直接断言 `Missing Core save block table` 并杀死 EngineCore。断言是上游 `a5df1888be`（#21167）新加的；旧版本同样会造这个无效 save job，但 worker 侧 `can_put=False` 会忽略，所以升级前不报错。这个补丁在 V1/V2 下都需要。

#### KV 连接器选择（V1 / V2）

1.2 现在用 `MooncakeConnectorV2`（`kv-p.json` / `kv-d.json` 的第一个子连接器）：

- V2 默认 pull 模式（`use_layerwise=false`），启动日志会打印 `MooncakeConnector is setting the KV cache layout to HND for direct D2D transfer` 和 `Using LBHNC KV cache layout`；decode 仍可用 `FULL_DECODE_ONLY`。
- 端口：worker 握手占 `[kv_port, kv_port + TP×DP×PP×PCP)`，再加一个 scheduler control port（`kv_port + max_device_id + dp_index`）。TP4 时 P 为 `28000-28004`、D 为 `28100-28104`。
- V1 在 hybrid + DFlash2（draft 是 sliding-window 组）+ 长 prompt 下会触发 `Insufficient remote KV blocks for PD transfer`，新部署直接用 V2。
- 切换连接器会改变 KV 物理布局，必须从空池开始（`make down` 会清掉 `/dev/shm` 里的 memcache 段），不要把旧池对象接回来。

#### 切换 vLLM 的 fork / 分支

vLLM 自身也支持同样的切换，用于验证上游 PR 或本地补丁（镜像内 `/vllm-workspace/vllm` 是 **editable install**，`__editable__.vllm-0.33.0+empty.pth` 指向该目录，换源码立即生效，**不需要 pip 重装**）：

```bash
VLLM_REPO=https://github.com/YOUR_ACCOUNT/vllm.git
VLLM_BRANCH=fix/YOUR_BRANCH
VLLM_FETCH_PROXY=http://YOUR_PROXY:PORT
```

启动日志会打印 `[vllm] pinned to <branch> @ <sha> (image: <sha>)`。几个前提：

- **只替换 Python 源码**。`csrc/`、`vllm/vllm_flash_attn/` 的编译产物是镜像按自带 commit 预编译的；分支改了这些目录时脚本会打 `WARN: branch differs from the image build ...`，此时必须重建镜像，否则 import 失败或 kernel 不匹配。
- 镜像里的 vllm 是 **shallow clone**，脚本自动用 `--depth=1` 取目标分支，不会把整段历史拉进容器。
- 分支的 `pyproject.toml` 版本号不会更新安装元数据（仍是 `0.33.0+empty`）；`vllm_version_is(...)` 之类的版本判断读的是包版本，必要时用 `importlib.metadata` 之外的证据确认实际 commit。
- vllm 先于 vllm-ascend 切换，两者要相互匹配：vllm-ascend 的 `main` 同时看护 vLLM main 与 `v0.33.0` tag，换到别的上游基线时插件未覆盖的接口可能报错。
- 容器内直连 GitHub 可能被拦（典型报错 `OpenSSL SSL_read: SSL_ERROR_SYSCALL`），此时必须配 `VLLM_FETCH_PROXY`（与 `VLLM_ASCEND_FETCH_PROXY` 可以用同一个代理）。
- fetch 失败默认**静默回退**到镜像自带版本；验证分支时建议加 `VLLM_PIN_REQUIRED=1`（vllm-ascend 对应 `VLLM_ASCEND_PIN_REQUIRED=1`），拉不到就直接退出，避免"以为在跑分支、其实在跑镜像"。

#### 镜像外的额外 Python 包（例如 xlite）

镜像里没有、但 vLLM 运行时需要 `import` 的包，不必为此重建镜像。在 `hosts/<host>/runtime.env` 里按与 CLI 参数相同的 P/D/S 前缀约定写：

```bash
# P/D/S 共享
EXTRA_PIP_PACKAGES=xlite==0.2.0rc5
# 只给 decode 装（覆盖 COMMON_ 与全局）；prefill 用 P_，单实例用 S_
# D_EXTRA_PIP_PACKAGES=xlite==0.2.0rc5
```

容器启动时会在 `exec vllm` 之前安装到 `/root/.cache/vllm-ascend/pip/<hash>`（宿主机是 `${CACHE_ROOT}/vllm-ascend/pip/<hash>`），并把该目录前置到 `PYTHONPATH`：

- 目录名由 Python 版本、包规格和 `EXTRA_PIP_ARGS` 哈希得到；同一组规格只装一次，容器重建/重启直接复用。pip 自身的下载缓存不再保留（`--no-cache-dir`），避免和 `CACHE_ROOT` 的权限/生命周期纠缠。
- 默认加 `--no-deps`：镜像已经是完整的 vLLM 环境，避免 pip 把 `torch` / `numpy` 再装一份；包依赖不在镜像里时，把依赖也写进列表，或改用自建镜像。
- 内网源用 `PIP_INDEX_URL` / `PIP_EXTRA_INDEX_URL` / `PIP_TRUSTED_HOST`，需要代理时同时设 `HTTP_PROXY` / `HTTPS_PROXY`；要改 pip 行为时设 `EXTRA_PIP_ARGS`（会替换默认的 `--no-deps`）。
- `make args` 只打印 `[pip] DRY_RUN: would install: ...`，不会真的安装；第一次 `make up` 才装。P/D 同时启动时用临时目录 + 原子 rename，避免并发装出半成品。
- 版本要和 vllm-ascend 分支的 requirements 对齐（当前分支的 `requirements-nightly.txt` 是 `xlite==0.2.0rc5`）；换镜像后如果 ABI 不匹配，删掉 `${CACHE_ROOT}/vllm-ascend/pip` 或换一个 spec 即可。
- 没有外网时可以把 wheel 放到 `hosts/<host>/`（仓库以只读方式挂到 `/opt/vllm`），`EXTRA_PIP_PACKAGES` 直接写容器内路径，例如 `/opt/vllm/hosts/<host>/xlite-0.2.0rc5-cp312-cp312-manylinux2014_aarch64.whl`。

#### additional-config 叠加

`P_/D_/S_ADDITIONAL_CONFIG` 除了单个 `@file`，也支持逗号分隔的多个 JSON 文件，按顺序做深层合并（对象递归合并，数组/标量后者覆盖前者）：

```bash
P_ADDITIONAL_CONFIG=@/opt/vllm/hosts/<host>/p-additional.json,@/opt/vllm/hosts/<host>/xlite.json
```

这样可以把实验特性的配置单独放在 `xlite.json` 里，不用改基础模板。`make init` 会生成一份 `hosts/<host>/xlite.json`（默认关闭）；要用时把 `enabled` 改成 `true`，并把上面的路径接到对应的 `*_ADDITIONAL_CONFIG`。以 XliteGraph 为例：

```json
{
  "xlite_graph_config": {
    "enabled": true,
    "full_mode": false
  }
}
```

`full_mode=false` 是 decode-only（默认推荐）；`full_mode=true` 时 vllm-ascend 会关闭 ACLGraph，文档建议同时加 `--enforce-eager`（配了投机解码时按文档处理）。Xlite 支持的模型、`block_size` / 并发等约束见 vllm-ascend 的 `graph_mode` 文档。

注意 xlite 适配器是按模型 `config.json` 的 `architectures` 注册的：启用前先确认它在支持列表里（当前如 `Qwen3_5ForConditionalGeneration` / `Qwen3_5MoeForConditionalGeneration` 还不在列表，强行启用会在建模型时报 `... not supported!`）。

### 参数命名约定

`engine/build_args.sh` 把环境变量自动转成 CLI 参数：

| 写法 | 结果 |
|---|---|
| `COMMON_MAX_MODEL_LEN=262144` | `--max-model-len 262144`（P/D/单实例共享） |
| `P_GPU_MEMORY_UTILIZATION=0.85` | `--gpu-memory-utilization 0.85`（仅 prefill） |
| `D_MAX_NUM_BATCHED_TOKENS=1536` | `--max-num-batched-tokens 1536`（仅 decode） |
| `S_PORT=8080` | `--port 8080`（仅单实例，同时也是对外端口） |
| `COMMON_ENABLE_PREFIX_CACHING=true` | `--enable-prefix-caching`（裸 flag） |
| `COMMON_ENABLE_PREFIX_CACHING=false` | 不添加 |
| `P_KV_TRANSFER_CONFIG=@/opt/vllm/hosts/<host>/kv-p.json` | 参数值从文件读取（JSON） |
| `S_ENGRAM_CONFIG=@/opt/vllm/hosts/<host>/engram.json` | 读成 `--engram-config '<json>'` |
| `S_KV_TRANSFER_CONFIG=@/opt/vllm/hosts/<host>/kv-single.json` | 读成 `--kv-transfer-config '<json>'` |
| `EXTRA_PIP_PACKAGES=xlite==0.2.0rc5` | 启动前补装到缓存目录，不生成 CLI 参数 |

- 大写转小写、下划线转连字符
- `P_` / `D_` / `S_` 同名键会覆盖 `COMMON_` 键
- 不以上述前缀开头的变量只作配置，不会变成参数
- 只有推导不出名字的才需要映射：`TP`、`SERVED_NAME`、`PREFIX_RETENTION`、`TOOL_PARSER`、`CHAT_TEMPLATE_KWARGS`、`MODEL_LOADER_CONFIG`、`ENABLE_EP`
- `NPUS`、`CAPTURE_MODE`、`COMPILATION_CONFIG`、`SPEC_TOKENS`、`SPEC_METHOD`、`SPEC_ENFORCE_EAGER`、`EXTRA_PIP_PACKAGES` 只给脚本用，不生成参数
- compilation-config 由脚本生成（V2 runner 的新字段）：prefill 用 token 网格 `MAX_NUM_SEQS × (SPEC_TOKENS + 1)`，decode 的 FULL 图用请求数网格 `1..MAX_NUM_SEQS`；不再手写已弃用的 `cudagraph_capture_sizes`
- 新版 `additional_config`：`ascend_warmup_config.enable_early_nz_warmup` 可把首次 NZ format cast 与权重加载重叠，缩短启动；dense Qwen3.5-family（`text_config.model_type=qwen3_5_text`）在 TP>1 时可用 `enable_flashcomm1` 开 dense SP，建议先在 P 实例验证，D 还要满足 DFlash2 的 `n×(K+1)` capture 约束
- 单实例模式下 `S_*` 覆盖 `COMMON_*`；例如 `S_MAX_NUM_SEQS` 会覆盖 `COMMON_MAX_NUM_SEQS`

用 `make args` 可以在真正启动前看到拼装结果；未知变量会变成 `--flag` 并由 vLLM 报错，所以建议每次改完参数先预览一次。

### 路径约定

- `MODEL_ROOT` 会原样挂载到容器内同名路径，`MODEL` / `DRAFT` 必须位于其下
- 本仓库以只读方式挂载到容器内 `/opt/vllm`，因此 `@` 参数写成 `/opt/vllm/hosts/<host>/...`
- `check.py` 会把容器内 `/opt/vllm/...` 映射回仓库根目录做存在性校验

## 单实例（聚合）部署

`compose.yaml` 里的 `single` 服务在 `profiles: ["single"]` 下，`STACK_MODE=single` 时激活；PD 相关的 `kv-master` / `kv-meta` / `prefill` / `decode` / `router` 都在 `profiles: ["pd"]` 下，不会启动。

```bash
make init HOST=qwen38 MODE=single
# 编辑 hosts/qwen38/.env、runtime.env、host.yaml
make check HOST=qwen38
make args HOST=qwen38      # 自动选择 single 服务
make up HOST=qwen38        # 176B 模型可加 UP_TIMEOUT=3600
```

已有 PD 主机切换成单实例时，先把 `STACK_MODE` 改成 `single`，再从 `hosts/.env.example` 补上 `S_*` 段（`check.py` 会按模式检查必填键），先 `make down` 再 `make up`，避免旧的 P/D 容器继续占卡。

单实例与 PD 的差异：

| 项目 | pd | single |
|---|---|---|
| 入口 | `router:8080` | `single:8080`（由 `S_PORT` 决定；单实例不启动 router，不会冲突） |
| 推理进程 | prefill + decode | 一个 vLLM（prefill/decode 聚合） |
| KV 基础设施 | mooncake + memcache | 可选：MemCache MetaService（`kv_both`） |
| NPU | P/D 各一组 | `S_NPUS` 指定，通常 8 卡 |
| 参数前缀 | `P_` / `D_` | `S_`（覆盖 `COMMON_`） |

### Qwen3.8-Flash-Next 示例

Qwen3.8-Flash-Next 是 125B 骨干 + 51B Engram（PLE）表的 MoE 模型，单实例 TP8 才放得下，因此不适合 1P1D。Ascend 侧建议使用与硬件匹配的镜像（A2 用通用 `v0.30.0-a2`，A3 可用 `qwen3.8-next-a3` / `v0.30.0-a3`）；镜像可以在单个主机的 `.env` 里覆盖：

### 为什么 32G×8 不适合 PD

以 `Eco-Tech/Qwen3.8-Flash-Next-w4a8` 为例：

- 整个 checkpoint 约 **180.9 GiB**；
- Engram/PLE 在这个 checkpoint 里是 **BF16**（128 个 shard × `[2,500,012, 160]`），约 **95.4 GiB**；
- 扣掉 Engram 后的骨干 + vision + MTP 约 **85.5 GiB**。

PD 分离意味着 P 和 D 各自加载一份完整骨干，并且各自把一份 Engram 放在宿主内存。4+4 分卡时每边只有 4×32=128 GB，扣掉约 91.8 GB 权重后只剩约 36 GB 给 KV/激活/图；宿主内存也要准备两份 ~95.4 GiB。Ascend 官方 Qwen3.8-Flash-Next PD 示例用的是 **A2 两台 8 卡机（每角色 8 卡）**，A3 用 16 卡，没有 4+4 的验证配置。

所以 32G×8 的建议是：**单实例 TP8 跑 `STACK_MODE=single`；要 PD 至少准备两台 8 卡机器。** 单实例下非 Engram 权重 TP8 后每卡约 10.7 GiB，剩余显存足够放 KV/激活；Engram 不占 NPU，但宿主内存按 ~96 GiB + 余量准备（建议 128 GB 以上，最好 256 GB）。

```bash
# hosts/<host>/.env
STACK_MODE=single
# 按实际硬件替换镜像
VLLM_IMAGE=quay.io/ascend/vllm-ascend:v0.30.0-a2

MODEL=/data/modelscope/models/Eco-Tech/Qwen3.8-Flash-Next-w4a8
# DFlash2 外部 draft；用模型自带 MTP 时改成 DRAFT= / SPEC_METHOD=qwen3_5_mtp / SPEC_TOKENS=3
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
S_ADDITIONAL_CONFIG=@/opt/vllm/hosts/<host>/s-additional.json
S_ENGRAM_CONFIG=@/opt/vllm/hosts/<host>/engram.json
# MemCache KV 池（AscendStoreConnector kv_both）；不用池时置空
S_KV_TRANSFER_CONFIG=@/opt/vllm/hosts/<host>/kv-single.json
MMC_SHM_SIZE=640g
HEALTH_MAX_WAIT=60m
STOP_GRACE=180s
```

`runtime.env` 建议补上（模型加载慢，健康检查要有足够时间）：

```bash
VLLM_ENGINE_READY_TIMEOUT_S=4800
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
```

要点：

- **Engram/PLE**：`S_ENGRAM_CONFIG` 默认指向 `engram.json`，内容是 `{"cpu_offload": true, "dp_shared_memory": false}`。这个 w4a8 checkpoint 的 PLE 是 BF16，约 **95.4 GiB / 102.4 GB**（不是 51 GB；51 GB 是 FP8 版本的大小），`cpu_offload=true` 会把它 pin 在宿主内存，建议至少 128 GB 宿主内存并留出运行余量；不要把它设成 `cpu_offload=false`，NPU 显存放不下。P/D 各跑一个进程时会各占一份，做 PD 时宿主内存要按两份算。宿主内存不足时，Ascend 侧目前没有官方 `disk_offload` 方案，只能换 PLE 更小的权重版本。
- **投机解码**：默认用 DFlash2 外部 draft（`DRAFT` 指向 `incoai/Qwen3.8-Flash-Next-DFlash2`，`SPEC_METHOD=dflash`，`SPEC_TOKENS=6`），脚本会生成 `--speculative-config '{"method":"dflash","model":"...","num_speculative_tokens":6}'`。想改用模型自带 MTP 头时，把 `DRAFT` 置空、`SPEC_METHOD=qwen3_5_mtp`、`SPEC_TOKENS=3`。`SPEC_METHOD=dflash` 但 `DRAFT` 为空时，`make args` 会直接报错。
- **上下文**：`COMMON_MAX_MODEL_LEN=262144` 是模型原生上限，不需要 YaRN；如果 8 卡显存吃紧，先降 `S_MAX_NUM_SEQS`，再考虑降上下文。
- **前缀缓存**：Qwen3.8-Flash-Next 上仍是实验特性。启用 `--enable-prefix-caching` 时必须同时 `--mamba-cache-mode align`，并按实际上下文长度/并发重新验证 NPU 显存。
- **additional-config**：`s-additional.json.example` 是 A2/A3 单实例模板（shared expert DP、FlashComm1、CPU 绑定、关闭 fused MC2 等）；A3 可把 `enable_static_kernel` 改为 `true`。注意：当前 vLLM 0.32 的 `Qwen4Exp HC` **不支持 sequence-parallel MoE**，而 Ascend 上 `enable_flashcomm1` 就是 SP MoE 开关；`TP8 + EP` 时必须保持 `enable_flashcomm1: false`，否则会报 `Qwen4Exp HC does not support sequence-parallel MoE`。等后续 vllm-ascend 支持 Qwen4Exp 的 SP 后再开。
- **KV 池**：`S_KV_TRANSFER_CONFIG` 指向 `kv-single.json`，内容是官方 KV Cache Pool 的 PD-Mixed 用法：`AscendStoreConnector` + `kv_role=kv_both` + `backend=memcache`。单实例会额外启动 `kv-meta`（MetaService），`mmc-local.conf` 的 `world_size` 不小于 TP，池大小约为 `rank 数 × dram.size`（例如 8 × 64GB = 512GB）。不需要池时把 `S_KV_TRANSFER_CONFIG` 置空。
- **/dev/shm**：单实例仍复用 `mmc-shm`。启用 KV 池时按池大小留足（例如 512GB 池配 `MMC_SHM_SIZE=640g`）；不启用池时 `128g` 左右即可。tmpfs 只按实际写入计费，上限大不会直接占内存。
- **A2 上的 Union GBSA**：vllm-ascend 从 #21627（11-25）起把 Qwen4Exp 的 prefill 切到 Union GBSA，依赖 `QsaUnionInputs` 算子；该算子只注册了 `ascend950` / `ascend910_93`，A2（`ascend910b`）的镜像里没有，会报 `aclnnQsaUnionInputs or aclnnQsaUnionInputsGetWorkspaceSize not in libopapi.so`。A2 上必须在 additional-config 里加 `"enable_qsa_union_prefill": false`（prefill 退回标准 GBSA），并把 vllm-ascend 固定到含 PR #23521 的分支（`deploy/vllm034-261129` 已包含该修复）；A3/A5 保持默认（Union）即可。等上游 #23696 把算子编进 A2 镜像后，这个开关和补丁都可以去掉。
- **DFlash2（Qwen3.8-Flash-Next）**：A2 上现在不要用。文档推荐的 `num_speculative_tokens=6/8` 会撞上游 QSA ring 断言（capacity 12 除不尽 block 512，见 vllm #54552 / #54912），只能降到 4；实测 K=4 比 MTP 慢 21~32%（draft 每步多约 31 ms，接受长度并没有变差）。`deploy/vllm034-261129` 上保持 `DRAFT=` + `SPEC_METHOD=qwen3_5_mtp` + `SPEC_TOKENS=3`。
- **镜像与版本**：Qwen3.8-Flash-Next 需要 vllm-ascend `v0.26.0rc` 以上，推荐 `v0.32.0rc`；不要拿跑 Qwen3.6/3.8-27B 的旧镜像直接启动。

## 常用命令

| 命令 | 作用 |
|---|---|
| `make init HOST=node1 [MODE=single]` | 从 `*.example` 生成 `hosts/<host>/` 和 `versions.env` |
| `make check HOST=node1` | 路径、端口、JSON、TP/world_size 一致性、`compose config`（按 `STACK_MODE` 校验） |
| `make args HOST=node1 [SERVICE=decode]` | 以 `DRY_RUN=1` 打印最终参数；single 模式默认打印 `single` |
| `make up HOST=node1` | `check` 后按 `STACK_MODE` 启动对应 profile，并等待健康检查 |
| `make down HOST=node1` | 停止并移除容器 |
| `make logs HOST=node1` | 跟踪日志 |
| `make ps HOST=node1` | 查看状态 |
| `make perf HOST=node1 ARGS="bench\|profile\|collect\|logstats ..."` | 性能诊断：取数 / 抓 trace / 现场取证（见下节） |
| `make install-unit` | 渲染并安装 systemd 单元（需要 sudo） |

`HOST` 可以包含点号（例如 `1.2`），Makefile 会自动把项目名转成合法形式（`vllm-1-2`）。

## 性能诊断

“decode 慢”要拆成三件事来看：**每秒出多少 token**、**每一步花在哪**、**图有没有真的命中**。
`make perf` 是这三个问题的最短路径（依赖宿主机 `python3` + `requests`，不需要在容器里装东西）。

### 1. 先取数字（不改启动参数）

```bash
# 单流解码速度：TTFT / TPOT / ITL
make perf HOST=qwen38 ARGS="bench --input-len 1024 --output-len 128 --concurrency 1 --num-prompts 8"
# 总吞吐：并发放大
make perf HOST=qwen38 ARGS="bench --input-len 1024 --output-len 128 --concurrency 8 --num-prompts 32"
```

> **`/health` 通过 ≠ 预热完成**：引擎刚起来时第一次请求要现场 JIT/建图，长 prompt 会出现
> 1~2 分钟的 TTFT。`bench` / `sweep` / `profile` 现在默认先跑 warmup（8192 和 1024 两种输入长度，
> 内容带随机 tag 以免命中正式压测的前缀缓存），用 `WARMUP_LENS=4096,1024` 调整，
> `NO_WARMUP=1` 跳过。也可以单独跑：`make perf HOST=qwen38 ARGS=warmup`。

输出 `ttft_ms_p50/p90`、`tpot_ms_p50/p90`（每个 token 的平均间隔）、`chunk_ms_p50`（每个
SSE chunk 的间隔，也就是一个引擎 step 的耗时）、`tokens_per_chunk`（一步出来几个 token，
等于投机解码的平均接受长度）、`output_tokens_per_s`、`decode_tokens_per_s_per_seq`。
所有请求带 `ignore_eos`，输出长度固定，方便不同配置横比。

注意 token 数取自服务端 `usage.completion_tokens` 而不是 chunk 数：开了投机解码后一个 chunk
可能带好几个 token，按 chunk 数算会把吞吐低估 2~3 倍。

### 2. 再看图覆盖与每步耗时（需要在 `.env` 里加参数并重建一次）

| `.env` | 参数 | 作用 |
|---|---|---|
| `COMMON_CUDAGRAPH_METRICS=true` | `--cudagraph-metrics` | 每个日志周期报告解码实际命中的 cudagraph 档位；没命中就是退回 eager/piecewise，速度会掉一个量级 |
| `COMMON_PER_REQUEST_SPEC_DECODE_METRICS=summary` | `--per-request-spec-decode-metrics summary` | 每请求的投机接受情况（MTP 草稿是不是白跑） |
| `COMMON_ENABLE_LOGGING_ITERATION_DETAILS=true` | `--enable-logging-iteration-details` | 每步的 ctx/gen 请求数、token 数与 `elapsed_ms`：区分“引擎空转”和“模型慢” |

服务端每 10s 的 stats 行本身也带 `Speculative metrics: Draft acceptance rate` 和
`Running/Waiting`；`make perf HOST=qwen38 ARGS=logstats` 可以实时盯这几行。

### 3. 逐算子 trace（torch_npu profiler，按需开启、平时零开销）

```bash
cp hosts/profiler.json.example hosts/qwen38/profiler.json
# hosts/qwen38/.env
S_PROFILER_CONFIG=@/opt/vllm/hosts/qwen38/profiler.json
make up-service HOST=qwen38 SERVICE=single     # --profiler-config 只能靠重建生效

make perf HOST=qwen38 ARGS="profile --input-len 256 --output-len 32 --concurrency 1 --num-prompts 4"
```

`profile` 会 `POST /start_profile` → 跑一小段固定负载 → `POST /stop_profile`，trace 落到
`torch_profiler_dir`（默认 `/root/.cache/vllm-profiles`，宿主机是 `${CACHE_ROOT}/vllm-profiles`），
每个 rank 一个目录，含 CPU + NPU 活动与 aclnn 算子名/耗时（也能看到 HCCL 通信算子）。
脚本随后用 `scripts/trace_top.py` 把本次 trace 的 top-N 算子按总耗时排序，并单独汇总集合通信占比；
想看别的 rank 就手动跑 `python3 scripts/trace_top.py <trace 目录> --top 30`。

要点：

- `--profiler-config` 只是“装上 profiler”，**不开 `/start_profile` 就没有开销**，可以常驻
- trace 期间时序失真，只用来找热点，不要用这段时间的吞吐报数
- 与 `additional_config.msmonitor_use_daemon` 互斥
- `torch_profiler_with_stack` 在 Ascend 上开销很大，`profiler.json.example` 里已经关掉

### 4. 现场取证

```bash
make perf HOST=qwen38 ARGS=collect      # 落到 perf-reports/<ts>/
```

抓启动参数/环境变量、vllm 与 vllm-ascend 的 commit、`/metrics` 关键指标、warning 汇总、
stats 尾部、`npu-smi` 利用率，用来判断“是卡在通信/图没命中/主机侧同步还是算子慢”。
另外启动日志里的 `Available KV cache memory: X GiB` 决定并发上限，和单步延迟是两件事，一起记录。

## 启动与关闭语义

- 引擎服务（prefill / decode / single）`restart: "no"`：崩溃就停住，不会无限重启；需要开机自启时用 `systemd/vllm-stack@.service`
- 基础设施与 router `restart: unless-stopped`：秒级启动，可独立重启；单实例模式不启动 router 与 Mooncake master，启用 KV 池时仍启动 `kv-meta`
- 引擎脚本以 `exec vllm serve ...` 结尾，容器 `PID 1` 就是 vLLM，`docker stop` 直接发给它
- `stop_grace_period` 建议不小于 vLLM 的退出时间（默认 120s）
- 健康检查：
  - `prefill` / `decode`：`curl 127.0.0.1:<port>/health`
  - `single`：`curl 127.0.0.1:${S_PORT}/health`
  - `start_interval: 2s`：端口一就绪就翻绿，`start_period` 只是告警上限
  - `router` 通过 `depends_on: condition: service_healthy` 等待两个引擎

## 关键约束

1. **KV 池依赖共享的 `/dev/shm`**
   `compose.yaml` 声明了一个 tmpfs 卷 `mmc-shm`，同时挂到 prefill 和 decode 的 `/dev/shm`。如果 P/D 各自使用独立的 `/dev/shm`，decode 将无法命中 prefill 写入池中的 segment。
   池大小 = rank 数 × `mmc-local.conf` 里的 `dram.size`，请让 `MMC_SHM_SIZE` 留出余量。单实例启用 KV 池时同理：8 卡 TP8 就是 8 × `dram.size`。

2. **设备节点按服务划分**
   `hosts/<host>/host.yaml` 只放列表型硬件差异（`/dev/davinci*` 等），prefill 与 decode 分别映射自己的卡，二者都保留 `davinci_manager`、`devmm_svm`、`hisi_hdc`；单实例模式用同一文件里的 `single:` 映射全部 8 卡。
   映射子集时，`P_NPUS` / `D_NPUS` / `S_NPUS` 必须写**容器内逻辑编号**（通常都是 `0,1,2,3` 或 `0..7`），物理卡由 `devices:` 决定；写成物理编号会导致 `ASCEND_RT_VISIBLE_DEVICES ... invalid / aclInit 107001`。

3. **单机 `network_mode: host`**
   容器直接使用宿主网络，端口不能重复；`BIND_IP` 决定监听地址。

4. **router 与 KV 连接器**
   `--kv-connector mooncake` 时，`--prefill <url> <port>` 的第二个参数是 bootstrap 端口。某些传输后端（例如 memfabric）握手语义不同，可以把它设成 `none`，让 router 直接使用 prefill 响应里的 `kv_transfer_params`。

5. **不要把真实配置提交进 git**
   `hosts/*`、`versions.env`、`*.secret.env` 已在 `.gitignore` 中。`git add -f` 会绕过它，注意不要手滑。

6. **单实例的 Engram/PLE 吃宿主内存**
   Qwen3.8-Flash-Next 的 51B n-gram 表在这个 w4a8 checkpoint 里是 BF16，约 95.4 GiB，通过 `--engram-config '{"cpu_offload":true}'` 放在宿主内存；机器至少预留 95.4 GiB + 运行余量（建议 128 GB 以上宿主内存）。`/dev/shm` 与宿主内存是两笔账，不要互相占用。单实例启动后 CPU 内存会明显上涨，属于正常现象。

7. **static kernel 编译缓存必须挂载**
   `torch_npu` 把 static kernel 的 dump/编译产物和 `static_kernel_cache` 放在 `<cwd>/static_kernel_compile_outputs`。容器默认 cwd 是 `/workspace`，不挂载就会在每次 `down/up` 后重编。`compose.yaml` 固定 `working_dir: /workspace`，并把 `${STATIC_KERNEL_CACHE_DIR:-${CACHE_ROOT}/static-kernel}` 挂到该路径；同一 CANN、设备、算子图下重启会直接安装缓存 run 包。换镜像/CANN 版本或算子图变化导致缓存 key 变化时会自动 miss，需要强制重编就清空该目录。
   Super kernel 不单独落盘：它和 static kernel 是同一次 `op_compiler` 调用（`--enable_super_kernel`），产物在同一个 `result_root`，配置也参与 cache key。因此同一挂载同时覆盖两者；从关到开只会多一份 cache key，不会复用错配置。注意只写 `enable_static_kernel=true` 而不写 `enable_super_kernel` 时，vllm-ascend 会默认把 super kernel 也打开，需要显式写 `false` 才能保持关闭。

8. **`/dev/shm` 必须是 P/D 共享卷，不能用 `shm_size` 隔离**
   MemCache 的 `host_shm` 协议让 decode 的 rank 直接 mmap prefill rank0 创建的 `/dev/shm/memfabric_hybrid_0`；按容器隔离会报 `Imported shm file not ready ... /dev/shm/memfabric_hybrid_0`。同时 PreemptOffload 每个 rank 会建 `cpu_bytes_to_use_per_rank` 大小的文件，进程退出不会 unlink，重启几次就会把卷写满。所以 `make down` 用 `docker compose down --volumes` 连同该 tmpfs 卷一起删除；配置变更请走完整 down/up，避免长期只重启单个引擎。

9. **其他热启动缓存**
   `${CACHE_ROOT}` 已挂到 `/root/.cache`，vLLM 的 graph compile cache（`vllm/torch_compile_cache`）、`torch_extensions`、HuggingFace 等都在这里复用。`engine/common.sh` 另外把两个默认落在挂载点之外的缓存重定向进来：
   - `TRITON_CACHE_DIR`：默认 `~/.triton/cache`（Qwen4 线性注意力等自定义 kernel 会写），改为 `/root/.cache/triton`
   - `TIKTOKEN_CACHE_DIR`：默认 `/tmp/data-gym-cache`（tokenizer BPE），改为 `/root/.cache/tiktoken`

   `/workspace/runtime`、`/workspace/static_kernel_install` 是运行期状态/已安装 kernel，不是可复用缓存，不挂载；`VLLM_RPC_BASE_PATH`、`vllm_dist_*` 等进程间 IPC 也不应持久化。

## 推送前自检

```bash
# 1. 确认没有主机配置被跟踪
git ls-files | grep -E '^hosts/[^/]+/' && echo "有主机配置被跟踪！"

# 2. 扫描可能的敏感信息（按需补充关键字）
git grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}|/home/|/data/|secret|password' -- . ':!README.md'

# 3. 确认 versions.env 未被跟踪
git ls-files | grep -x versions.env && echo "versions.env 被跟踪！"
```

如果敏感信息已经进入过历史提交，仅删除文件不够，需要改写历史后再推送。

## 性能基线（Qwen3.8-Flash-Next / 8×A2）

记录一次实测基准，便于以后换镜像/改配置时判断“是不是变慢了”。测量条件：镜像
`ascendai/vllm-ascend:v0.32.0rc1-openeuler`，vllm-ascend `deploy/vllm032-261112`，
TP8 + EP8 + DP1，`max_model_len=262144`，`block-size=512`，`max_num_seqs=32`，
`max_num_batched_tokens=8192`，`FULL_DECODE_ONLY` + `npugraph_ex`，MTP `num_speculative_tokens=3`，
KV 池 `memcache`。所有数字都在 `perf.sh` 预热（逐档并发 prime）之后测得。

解码（1024 prompt / 128 输出，`make perf ARGS=sweep`）：

| 并发 | 总吞吐 | 单流 | TTFT p50 | TPOT p50 | 每步耗时 | 每步 token |
|---|---|---|---|---|---|---|
| 1 | 27 | 54.6 tok/s | 1.01 s | 18.3 ms | 52.7 ms | 2.63 |
| 8 | 156 | 26.6 | 1.55 s | 37.7 ms | 59.9 ms | 2.72 |
| 32 | 314 | 15.6 | 4.21 s | 64.1 ms | 87.2 ms | 2.76 |

`max_num_seqs=32` 是并发上限；每步 token 即 MTP 的平均接受长度（草稿接受率 0.55~0.6）。

TTFT / prefill（c=1）：固定开销约 0.8 s，之后约 **62k tok/s** 的 prefill 速率 ——

| prompt | TTFT p50 |
|---|---|
| 1k | 1.01 s |
| 8k | 0.88 s |
| 32k | 1.28 s |

所以长上下文（opencode 常见的 20k~100k）不会慢在 prefill，别指望调
`max_num_batched_tokens` 改善体感。

一步 53 ms 的构成（`profile` 抓 decode-only trace，100 step，rank0）：
AI Core 算子 35 ms + HCCL 14 ms，设备忙 97%（不是空转）。其中 `MatMulV2` 每步 484 次、
平均 16 µs；MoE 6.3 ms；索引搬运类（Slice/Cast/Index/IndexCheck）3.8 ms。

`enable_flashcomm1`（SP MoE）on/off 实测在噪声内（c=1 on 快 14%、c=8 off 快 17%、
c=32 on 快 8%）：关掉后每步慢 8~13%（SP 确实省每卡计算），但每步 token 多 6~14%
（SP 的切分影响 MTP 接受长度），互相抵消。性能打平的情况下建议保持 `false`：上游
`vllm/models/qwen4_exp/amd/model.py` 对 HC+SP 直接 `raise NotImplementedError`。

## 故障排查

| 现象 | 排查方向 |
|---|---|
| `make check` 报端口重复 | PD 模式看 `P_PORT` / `D_PORT` / `ROUTER_PORT` / `METRICS_PORT`；单实例看 `S_PORT` |
| 容器起来但 `/health` 一直不通 | `make logs`；检查模型路径、显存利用率、capture 配置 |
| router 没启动 | 它依赖两个引擎 healthy；先看 `make ps` 与引擎日志 |
| 单实例起来后内存暴涨 | Engram/PLE 在 CPU offload，这个 w4a8 checkpoint 的 BF16 表约 95.4 GiB，宿主内存至少 128 GB；`free -h` 确认没有触发 OOM |
| 单实例报 `SPEC_METHOD=dflash 需要 DRAFT` | 用模型自带 MTP 时改成 `SPEC_METHOD=qwen3_5_mtp` 并让 `DRAFT` 为空 |
| 单实例 KV 池没生效 | 确认 `S_KV_TRANSFER_CONFIG` 非空、`kv-meta` 健康、`mmc-local.conf` 的 `world_size` ≥ TP |
| decode 的池命中率始终为 0 | 确认 `mmc-shm` 同时挂载到 P/D，且 `kv-meta` 只有一份 |
| `docker compose config` 报项目名非法 | 主机名含点号时用 Makefile 的封装，不要手敲 `-p` |
| 长 prompt 并发上不去 | 看 decode 的 `vllm:kv_cache_usage_perc` 与 `request_queue_time_seconds` |
| 启动正常，第一条长请求报 `aclnnQsaUnionInputs ... not in libopapi.so` | A2 镜像没有 Union GBSA 算子：additional-config 加 `"enable_qsa_union_prefill": false`，并用含 PR #23521 的 vllm-ascend 分支 |
| 引擎日志刷 `Trying to connect to 127.0.0.1:6000 ... errno:111` / `[RECOVER] attempt N/5` | KV 池的 MemCache config store 没在跑：多半是 `down` 之后只用 `up-service --no-deps` 重建了引擎，`kv-meta` 没回来。用 `make up HOST=...` 把整个栈拉起 |
| 第一次请求 TTFT 1~2 分钟，之后就正常 | 引擎的 JIT/建图还没热身，先打一条长请求预热（`make perf HOST=... ARGS=warmup`） |

## 已知限制

- 覆盖单机 1P1D 与单机单实例，不涉及多机调度与 Kubernetes
- 面向 Ascend（`--quantization ascend`、`davinci*`、HCCL、Mooncake/AscendStore），不是跨加速器的通用部署
- `vllm-router` 0.1.17 的 Mooncake 模式要求 prefill 在 8998 提供 `/query` bootstrap，而 vllm-ascend 的 `MooncakeConnectorV1` 不提供，因此默认用 `shim/pd_proxy.py` 做 PD 编排；`router/Dockerfile` 保留给后续兼容版本
- 单实例模式下没有 router，健康检查/端口/超时都直接落在 `single` 上；PD 专属的 `P_*` / `D_*` 配置会被忽略，`check.py` 也不会再要求它们
- 通过 router 访问 Anthropic `/v1/messages` 的组合未在本骨架中验证，需要时请单独测试
- **P 的 prefill 图（`P_CAPTURE_MODE=PIECEWISE`）当前不可用**：Qwen4Exp 在 vllm-ascend 基线 `1557e5b953`（vllm `0.1.dev1+g65ada0c40`）上，token 级 prefill 图会因 capture/replay 几何不一致（padded 行 vs live 行）导致 QSA/GBSA 元数据错位，输出随机话题且不可复现；`1024,2048,4096` 与 `1024..16384` 两组网格都复现。默认已改为 `NONE`。参考：vLLM #63406（引入 prefill token 图，无 e2e）、vllm-ascend #23192（同类修复仅覆盖 FULL）、#23792（PIECEWISE 内 Python-only op 不执行）
- `enable_flashcomm1=true`（SP-MoE）在 Qwen4-35B-A3B / 8×A2 / TP4+EP4 / MTP K=3 上已验证正确；但需 `P_CAPTURE_MODE=NONE` 配合，否则会被上面的 prefill 图问题掩盖
- 未附带 LICENSE，使用前请自行选择

## 设计取舍

- **一个进程一个容器**：避免 bash supervisor 吞信号、退出码不可见、重启策略失控
- **参数来自环境变量**：新增一个 vLLM 参数只需改 `.env`，不用改脚本；推导不出的才进映射表
- **真实的配置不进 git**：仓库只保留模板与逻辑，避免把地址、路径、密钥带进公开历史
- **不做跨硬件抽象**：设备节点、连接器、镜像本来就是平台特有的，强行抽象只会让排错更难
- **PD 编排用 shim 而不是 vllm-router**：后者的 Mooncake 实现与 vllm-ascend 的连接器不兼容；shim 直接使用 prefill 响应里的 `kv_transfer_params`，行为可预测
- **单实例与 PD 共用一套编排**：用 compose profile 切换，避免维护两份 compose；参数仍然走 `COMMON_` / `S_` 约定，单实例不需要额外的启动脚本分支
