# 配置参考

本文档描述 vLLM Ascend 单机部署骨架的配置体系：环境变量分层、引擎参数生成约定、端口与路径、源码分支固定、额外 Python 包、`additional-config`、KV 连接器以及 router/gateway 运行参数。部署流程与命令见 [运行与维护](operations.md)，系统架构见 [架构与仓库结构](architecture.md)。

## 三层环境变量

`compose.yaml` 按顺序向引擎服务注入三个环境文件，后者覆盖前者：

| 文件 | 内容 | 是否提交 |
|---|---|---|
| `env/common.env` | 与加速器无关的通用变量（`OMP_*`、`PYTHONHASHSEED`、`PYTHONWARNINGS`、`VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS`） | 是 |
| `hosts/<host>/runtime.env` | 加速器/镜像相关变量（`HCCL_*`、`ASCEND_*`、`PYTORCH_NPU_ALLOC_CONF`）、额外 pip 包与源码分支固定配置 | 否 |
| `hosts/<host>/.env` | IP、网卡、端口、模型路径、引擎参数、KV 连接器、router/gateway 参数 | 否 |

Makefile 的 compose 调用还会先加载 `versions.env`，再加载 `hosts/<host>/.env` 做变量插值，因此 `hosts/<host>/.env` 中的 `VLLM_IMAGE` 可覆盖全局版本。router 容器不使用 `env_file`，而是由 `compose.yaml` 的 `router.environment` 显式把 `root_init`、`router_entry` 与 `gateway.config` 读取的全部变量从 `hosts/<host>/.env` 传入（见下文「Router / Gateway 运行参数」）。

`HCCL_IF_IP`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`、`HCCL_SOCKET_IFNAME` 由 `BIND_IP` 与 `NIC` 在 `engine/common.sh` 中派生，无需重复配置；纯参数/网格函数位于 `engine/lib.sh`（可在干净环境单独 source 测试）。

## 参数命名约定

环境变量到 CLI 参数的转换由 `engine/lib.sh` 实现（`engine/build_args.sh` 保留为兼容加载入口），规则：

| 写法 | 结果 |
|---|---|
| `COMMON_MAX_MODEL_LEN=262144` | `--max-model-len 262144`（P/D/单实例共享） |
| `P_GPU_MEMORY_UTILIZATION=0.85` | `--gpu-memory-utilization 0.85`（仅 prefill） |
| `D_MAX_NUM_BATCHED_TOKENS=1536` | `--max-num-batched-tokens 1536`（仅 decode） |
| `S_PORT=8300` | `--port 8300`（仅单实例，引擎内部监听端口） |
| `ROUTER_PORT=8080` | gateway/router 对外监听端口（PD 与 single 共用） |
| `COMMON_ENABLE_PREFIX_CACHING=true` | `--enable-prefix-caching`（布尔 flag） |
| `COMMON_ENABLE_PREFIX_CACHING=false` | 不添加该参数 |
| `COMMON_MM_DEVICE_DO_NORMALIZE=false` | `--no-mm-device-do-normalize`（`true` 为 `--mm-device-do-normalize`） |
| `P_KV_TRANSFER_CONFIG=@/opt/vllm/hosts/<host>/kv-p.json` | 参数值从 JSON 文件读取 |
| `S_ENGRAM_CONFIG=@/opt/vllm/hosts/<host>/engram.json` | 读取为 `--engram-config '<json>'` |
| `S_KV_TRANSFER_CONFIG=@/opt/vllm/hosts/<host>/kv-single.json` | 读取为 `--kv-transfer-config '<json>'` |
| `EXTRA_PIP_PACKAGES=xlite==0.2.0rc5` | 启动前安装到缓存目录，不生成 CLI 参数 |

规则：

- 变量名转为小写，下划线转为连字符。
- `P_` / `D_` / `S_` 同名键覆盖 `COMMON_` 键。
- 不以上述前缀开头的变量仅作为配置，不生成参数。
- 无法通过名称推导的参数需要显式映射：`TP`、`SERVED_NAME`、`PREFIX_RETENTION`、`TOOL_PARSER`、`CHAT_TEMPLATE_KWARGS`、`MODEL_LOADER_CONFIG`、`ENABLE_EP`。
- `NPUS`、`CAPTURE_MODE`、`PREFILL_CAPTURE_TOKENS`、`COMPILATION_CONFIG`、`SPEC_TOKENS`、`SPEC_METHOD`、`SPEC_ENFORCE_EAGER`、`SPEC_INDEX_SHARE`、`EXTRA_PIP_PACKAGES` 仅供脚本使用，不生成参数。
- 投机解码由脚本统一拼装：`DRAFT` 非空时为外部 draft（`--speculative-config` 含 `method/model/num_speculative_tokens`）；`DRAFT` 为空且 `SPEC_TOKENS>0` 时为模型原生 MTP（`method` 默认 `qwen3_5_mtp`，并带 `enforce_eager` 与 `index_share_for_mtp_iteration`）。P/D/single 使用同一规则，按前缀覆盖 `SPEC_*`（`P_SPEC_METHOD` 等）；`SPEC_METHOD=dflash*` 且 `DRAFT` 为空会直接报错。PD 下 P/D 必须使用相同的 speculative 配置。
- `compilation-config` 由脚本生成（V2 runner 新字段），不再手写已弃用的 `cudagraph_capture_sizes`：
  - prefill token 网格优先使用显式配置的 `P_PREFILL_CAPTURE_TOKENS`（逗号分隔，排序去重，支持中文逗号）；未设置时回退为 `(SPEC_TOKENS + 1) × 1..MAX_NUM_SEQS`。`P_CAPTURE_MODE=PIECEWISE` 等 token 图模式下 `check.py` 会对未设置档位给出警告。
  - `FULL_DECODE_ONLY`：decode 使用请求数网格 `1..MAX_NUM_SEQS`，并显式写入空的 `prefill_cudagraph_capture_token_sizes`。
  - `FULL` / `FULL_AND_PIECEWISE`：同时生成 prefill token 网格与 decode 请求数网格。
  - `PIECEWISE` / `NONE`：按 token 网格生成 `prefill_cudagraph_capture_token_sizes`（`NONE` 时引擎不建图，等价 eager）。
  - 单实例同样支持 `S_PREFILL_CAPTURE_TOKENS`（`engine/single.sh` 会把 `effective S PREFILL_CAPTURE_TOKENS` 传给 `compilation_config`），`S_*` 对 `COMMON_*` 的覆盖规则与 `P_*` 一致。
- 单实例模式下 `S_*` 覆盖 `COMMON_*`，例如 `S_MAX_NUM_SEQS` 覆盖 `COMMON_MAX_NUM_SEQS`；`S_PORT` 只决定单实例引擎内部端口，对外入口始终是 `ROUTER_PORT`。
- `ROUTER_IMPL` 仅 PD 模式生效（`pd` 或 `layerwise`）；single 模式固定使用一跳单实例拓扑。

建议在启动前使用 `make args` 预览拼装结果。无法识别的变量会作为 `--flag` 传给 vLLM 并导致启动报错。

## 端口、主机与容器参数

| 变量 | 模板默认值 | 作用 |
|---|---|---|
| `STACK_MODE` | `pd` | `pd`（Prefill/Decode 分离）或 `single`（单实例聚合） |
| `ROUTER_IMPL` | `pd` | PD 拓扑实现：`pd`（P-first gateway）或 `layerwise`（官方 D-first proxy）；single 忽略 |
| `BIND_IP` / `NIC` | 占位符 | 绑定地址与 HCCL 网卡；派生 `HCCL_IF_IP` 与各类 `*_SOCKET_IFNAME` |
| `ROUTER_PORT` | `8080` | router/gateway 唯一对外入口端口（PD 与 single 共用） |
| `P_PORT` / `D_PORT` | `8100` / `8200` | PD 引擎内部端口 |
| `S_PORT` | `8300` | 单实例引擎内部端口，必须与 `ROUTER_PORT` 不同 |
| `METRICS_PORT` | `29000` | 保留兼容项；`check.py` 仍将其纳入端口冲突检查，当前 compose/gateway 不监听该端口（gateway 指标走 `ROUTER_PORT/metrics`） |
| `MODEL_ROOT` / `MODEL` / `DRAFT` | 占位符 / 空 | 模型根目录与权重路径；`MODEL`/`DRAFT` 必须位于 `MODEL_ROOT` 之下；使用外部 draft 时 `DRAFT` 非空 |
| `CACHE_ROOT` | 占位符 | 挂载到容器 `/root/.cache`；日志原始文件、编译缓存、pip、capture、spool 等均在此或由 compose 绑定于其下 |
| `STATIC_KERNEL_CACHE_DIR` | `/data/cache/static-kernel` | 挂载到 `/workspace/static_kernel_compile_outputs`；默认值不随 `CACHE_ROOT` 变化 |
| `MMC_SHM_SIZE` | `820g` | `mmc-shm` tmpfs 卷上限 |
| `HUGEPAGES_REQUIRED` | `false` | 是否严格校验 2M HugePages 与 `/dev/hugepages`（详见 operations） |
| `ENGINE_UID` / `ENGINE_GID` | `1500` / 宿主机 `HwHiAiUser` gid | 容器最终运行账号与组（详见 operations） |
| `STOP_GRACE` | `240s` | 引擎容器停止宽限，需不小于 `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS`（60s）加余量 |
| `HEALTH_START_INTERVAL` / `HEALTH_INTERVAL` / `HEALTH_MAX_WAIT` | `10s` / `15s` / `30m` | 引擎健康检查节奏与 `start_period` |
| `LOG_MAX_SIZE` / `LOG_MAX_FILE` | `100m` / `3` | Docker json-file 日志轮转 |

端口相关键、`STACK_MODE` 与 `P_`/`D_`/`S_` 参数的有效性由 `scripts/deploycheck/` 按模式校验：single 模式忽略 `P_*`/`D_*` 与 `P_PORT`/`D_PORT`、`KV_CONNECTOR` 等 PD 专用键；`METRICS_PORT` 在两种模式下都参与重复检查。

## 路径约定

- `MODEL_ROOT` 原样挂载到容器内同名路径，`MODEL` 与 `DRAFT` 必须位于其下。
- 仓库以只读方式挂载到容器内 `/opt/vllm`，因此 `@` 参数应写成 `/opt/vllm/hosts/<host>/...`。
- `check.py`（CLI 编排入口，规则与宿主适配器在 `scripts/deploycheck/`）会将容器内 `/opt/vllm/...` 映射回仓库根目录进行存在性校验。
- 配置与脚本路径相关变量：`hosts/<host>/` 由 `make init` 生成；日志原始文件在 `${CACHE_ROOT}/vllm-logs/`；profiler trace 在 `${CACHE_ROOT}/vllm-profiles/`（默认 `torch_profiler_dir=/root/.cache/vllm-profiles`）；capture 在 `${CACHE_ROOT}/pd-capture/`（容器内 `/tmp/pd_capture`）；spool 目录绑定 `${CACHE_ROOT}/gateway-events/`（容器内 `/tmp/gateway-events`）。

## 切换 vLLM / vllm-ascend 源码分支

当镜像内 `/vllm-workspace/vllm-ascend` 的 commit 与目标分支不一致时，可在 `runtime.env` 中配置：

```bash
VLLM_ASCEND_REPO=https://github.com/YOUR_ACCOUNT/vllm-ascend.git
VLLM_ASCEND_BRANCH=deploy/YOUR_BRANCH
VLLM_ASCEND_FETCH_PROXY=http://YOUR_PROXY:PORT
```

容器启动时会先执行 `git fetch` 与 `checkout`，再启动 `vllm serve`（入口最终 `exec python3 log_dedupe.py -- vllm serve ...`）；未设置时直接使用镜像自带版本。镜像版本与分支不一致的典型症状是 DFlash2 / aclgraph 相关的 `Forward context is not set` 断言。

固定必须生效的补丁分支时，增加 `VLLM_ASCEND_PIN_REQUIRED=1`，fetch 失败将直接退出，避免静默回退到镜像版本。拉取默认最多尝试 5 次，每次超时 `GIT_FETCH_TIMEOUT_S`（默认 60s），重试间隔 `GIT_RETRY_SLEEP_S`（默认 3s）。

vLLM 自身支持相同机制，用于验证上游 PR 或本地补丁。镜像内 `/vllm-workspace/vllm` 为 editable install，`__editable__.vllm-<版本>+empty.pth` 指向该目录（当前 nightly 镜像内置 vLLM 0.34.0，对应 `0.34.0+empty`，以镜像实际文件为准），更换源码后无需重新执行 `pip install`：

```bash
VLLM_REPO=https://github.com/YOUR_ACCOUNT/vllm.git
VLLM_BRANCH=fix/YOUR_BRANCH
VLLM_FETCH_PROXY=http://YOUR_PROXY:PORT
```

启动日志会打印 `[vllm] pinned to <branch> @ <sha> (image: <sha>)`。使用前需注意：

- **仅替换 Python 源码。** `csrc/` 与 `vllm/vllm_flash_attn/` 的编译产物由镜像按自带 commit 预编译。若分支修改了这些目录，启动脚本会输出 `WARN: branch differs from the image build ...`，此时必须重建镜像，否则可能出现 import 失败或 kernel 不匹配。
- 镜像内 vLLM 为 shallow clone，脚本使用 `--depth=1` 获取目标分支，不会将完整历史拉入容器。
- 分支的 `pyproject.toml` 版本号不会更新安装元数据（仍为镜像自带版本，例如 `0.34.0+empty`）。`vllm_version_is(...)` 等版本判断读取包版本，必要时需通过其他证据确认实际 commit。
- vLLM 应先于 vllm-ascend 切换，两者版本需匹配。vllm-ascend 的 `main` 同时兼容上游 main 与发布 tag，切换到其他上游基线时，插件未覆盖的接口可能报错。
- 容器内访问 GitHub 可能被拦截（典型错误为 `OpenSSL SSL_read: SSL_ERROR_SYSCALL`），此时需配置 `VLLM_FETCH_PROXY`（可与 `VLLM_ASCEND_FETCH_PROXY` 相同）。
- fetch 失败默认静默回退到镜像版本。验证分支时建议设置 `VLLM_PIN_REQUIRED=1`（vllm-ascend 对应 `VLLM_ASCEND_PIN_REQUIRED=1`），拉取失败时直接退出。

## 额外 Python 包

镜像中不存在、但运行时需要导入的包，可在 `hosts/<host>/runtime.env` 中按 P/D/S 前缀配置，无需重建镜像：

```bash
# P/D/S 共享
EXTRA_PIP_PACKAGES=xlite==0.2.0rc5
# 仅对 decode 生效（覆盖 COMMON_ 与全局）；prefill 使用 P_，单实例使用 S_
# D_EXTRA_PIP_PACKAGES=xlite==0.2.0rc5
```

容器启动时会在启动 `vllm serve` 之前将包安装到 `/root/.cache/vllm-ascend/pip/<hash>`（宿主机路径为 `${CACHE_ROOT}/vllm-ascend/pip/<hash>`，可用 `EXTRA_PIP_ROOT` 覆盖根目录），并将该目录前置到 `PYTHONPATH`：

- 目录名由 Python 版本、包规格与 `EXTRA_PIP_ARGS` 的哈希生成。相同规格只安装一次，容器重建或重启时直接复用。pip 自身下载缓存不再保留（`--no-cache-dir`），避免与 `CACHE_ROOT` 的权限和生命周期管理冲突。
- 默认使用 `--no-deps`。镜像已提供完整的 vLLM 环境，该选项可避免 pip 重复安装 `torch`、`numpy` 等依赖。若包依赖不在镜像中，需将依赖一并写入列表，或改用自建镜像。
- 内网源通过 `PIP_INDEX_URL`、`PIP_EXTRA_INDEX_URL`、`PIP_TRUSTED_HOST` 配置；需要代理时同时设置 `HTTP_PROXY` 与 `HTTPS_PROXY`。需要修改 pip 行为时设置 `EXTRA_PIP_ARGS`（会替换默认的 `--no-deps`）。
- `make args` 仅打印 `[pip] DRY_RUN: would install: ...`，不会实际安装；首次 `make up` 时才执行安装。P/D 同时启动时使用临时目录与原子 rename，避免并发安装产生不完整目录。
- 包版本应与 vllm-ascend 分支的 requirements 对齐。更换镜像后若出现 ABI 不匹配，可删除 `${CACHE_ROOT}/vllm-ascend/pip` 或更换包规格。
- 无外网环境可将 wheel 放入 `hosts/<host>/`（仓库以只读方式挂载到 `/opt/vllm`），并将 `EXTRA_PIP_PACKAGES` 写为容器内路径，例如 `/opt/vllm/hosts/<host>/xlite-0.2.0rc5-cp312-cp312-manylinux2014_aarch64.whl`。

## additional-config 叠加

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

## KV 连接器选择

PD 模式建议使用 `MooncakeConnectorV2`（`kv-p.json` / `kv-d.json` 的第一个子连接器）：

- V2 默认使用 pull 模式（`use_layerwise=false`）。启动日志会打印 `MooncakeConnector is setting the KV cache layout to HND for direct D2D transfer` 与 `Using LBHNC KV cache layout`；decode 仍可使用 `FULL_DECODE_ONLY`。
- 端口分配：worker 握手占用 `[kv_port, kv_port + TP×DP×PP×PCP)`，另有一个 scheduler control port（`kv_port + max_device_id + dp_index`）。TP4 时 P 为 `28000-28004`，D 为 `28100-28104`。
- V1 在 hybrid + DFlash2（draft 为 sliding-window 组）以及长 prompt 场景下可能触发 `Insufficient remote KV blocks for PD transfer`，新部署建议直接使用 V2。
- `ROUTER_IMPL=layerwise` 与 `use_layerwise=true` 必须配套：Mooncake `use_layerwise=true` 要求 `ROUTER_IMPL=layerwise`；AscendStore layerwise 还要求 kv-p/kv-d 两侧的 MooncakeConnectorV2 都设置 `use_layerwise=true`（提供 slot-release fence）。`check.py` 会校验这些组合。
- 切换连接器会改变 KV 物理布局，必须从空池开始。`make down` 会删除 `/dev/shm` 中的 memcache 段，不应复用旧池对象。
- `mmc-local.conf` 的 `world_size`：PD 模式 `check.py` 要求不小于 `TP × 2`，单实例启用 KV 池时要求不小于 `TP`。
- **PD + HiSparse Decode（Qwen4 QSA C8）**：P 侧 `kv-p.json` 仅用普通 Prefill KV（`kv_producer`，不含 `HiSparseConnector`）；D 侧 `kv-d.json` 顶层为 `MultiConnector` + `kv_consumer`，`HiSparseConnector`（`host_pool_gib`）**必须排在** `MooncakeConnectorV2`（`transfer_backend=memfabric`、`use_layerwise=false`）之前。D 侧需设置 `D_ATTENTION_CONFIG=@/opt/vllm/hosts/<host>/attention-d.json`（含 `hisparse_config`，见 `hosts/attention-d.json.example`），P 侧 `P_ATTENTION_CONFIG` 留空且不得包含 `hisparse_config`。`check.py` 会按模型 `config.json` 与 `max_model_len/block_size` 估算 `host_pool_gib` 启动下限（Qwen4 按每 rank 计费，包含 MTP draft 层），并拒绝 `memfabric_host_staging`、非法 `memfabric_transfer_protocol` 等无效项。

## Router / Gateway 运行参数

`shim/router_entry.py` 在启动时读取 CLI 参数与环境变量，通过 `gateway.config.load_settings()` 一次性汇总为 `GatewayConfig`。主要参数：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `STACK_MODE` / `ROUTER_MODE` | `pd` | 拓扑模式；router 优先读 `ROUTER_MODE`，否则 `STACK_MODE` |
| `ROUTER_IMPL` | `pd` | PD 实现：`pd` 或 `layerwise`（别名 `d-first`/`dfirst`） |
| `BIND_IP` / `GATEWAY_HOST` | `0.0.0.0` | 后端主机与 gateway 监听地址（`GATEWAY_HOST` 优先于 `BIND_IP`） |
| `ROUTER_PORT` / `P_PORT` / `D_PORT` / `S_PORT` | `8080` / `8100` / `8200` / `8300` | gateway 与后端端口 |
| `PD_MAX_RECOMPUTE_RETRIES` | `3` | PD decode 返回 `recomputed` 时的最大重算次数 |
| `PD_MAX_INFLIGHT` | `0` | 最大并发生成请求数；`0` 表示不限，超出返回 429 |
| `PD_PREFILL_TIMEOUT_S` | `1800` | prefill 总超时；decode 不设读超时 |
| `PD_CONNECT_TIMEOUT_S` / `PD_WRITE_TIMEOUT_S` | `10` / `60` | 上游连接与写超时 |
| `PD_MAX_BODY_BYTES` | `67108864` | 单请求 body 上限，超出返回 413 |
| `PD_RESET_TOKEN` | 空 | `/reset_prefix_cache` 的 Bearer token；空时不鉴权 |
| `OPENAI_API_KEY` | 空 | 转发给后端的 `Authorization: Bearer` key（透传时仅当客户端未自带时添加） |
| `PD_METRICS` | `true` | 是否启用 gateway Prometheus 指标 |
| `PD_BACKEND_CHECK_TIMEOUT_S` | `5` | 后端 `/v1/models` 就绪探测超时 |
| `PD_BACKEND_FAILURES_BEFORE_DOWN` | `2` | 后端连续失败多少次才标记不可用 |
| `LB_PROXY_LOG_FILE` | `/tmp/pd_proxy.log` | gateway 日志文件（文件名沿用历史名称，同时写 stdout） |

监控接口、capture 与重复检测相关变量（`PD_MONITOR*`、`PD_CAPTURE_*`、`PD_REPETITION_*`）的默认值、格式与语义统一记录在 [日志与监控](logging.md)「配置项汇总」；其中 `PD_MONITOR_SPOOL_TTL` 支持纯秒数或 `s/m/h/d` 后缀（如 `24h`）。启动日志 tail 的 P/D 日志路径可用 `QWEN36_PREFILL_LOG` / `QWEN36_DECODE_LOG` 覆盖（默认 `/tmp/qwen36_pd_prefill.log` / `/tmp/qwen36_pd_decode.log`）。

注意：compose 的 `router.environment` 显式透传 `root_init`、`router_entry` 与 `gateway.config` 读取的全部环境变量，包括 `HOST_ID`、`COMPOSE_PROJECT_NAME`、`STACK_MODE`、`ROUTER_MODE`、`ROUTER_IMPL`、`BIND_IP`、`GATEWAY_HOST`、各端口、`PD_MAX_*`、`PD_RESET_TOKEN`、`OPENAI_API_KEY`、`PD_METRICS`、`PD_BACKEND_*`、`LB_PROXY_LOG_FILE`、`PD_MONITOR*`、`PD_CAPTURE_*`、`PD_REPETITION_*`、`QWEN36_*` 与降权账号变量；每项都可用 `hosts/<host>/.env` 覆盖，默认值与 `GatewayConfig` 一致。router 不使用 `env_file`，避免把引擎/无关变量带入容器；新增 gateway 环境变量时需同步更新 `compose.yaml` 的 `router.environment`（`tests/config/unit/test_env_and_compose.py` 有静态契约检查）。修改 `hosts/<host>/.env` 中的 gateway 参数后需重建 router（`make router HOST=<host>` 或 `make up-service HOST=<host> SERVICE=router`；`make restart-service` 不会重新读取配置）。
