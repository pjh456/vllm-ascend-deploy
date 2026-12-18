# 单实例部署

本文档描述单实例（聚合）模式的部署方式、与 PD 模式的差异及参考配置。通用命令与运行约束见 [运行与维护](operations.md)，配置体系见 [配置参考](configuration.md)，系统架构见 [架构与仓库结构](architecture.md)。

## 模式说明

`compose.yaml` 中的 `single` 服务位于 `profiles: ["single"]` 下，`STACK_MODE=single` 时激活。`router` 的 profile 为 `["pd", "single"]`，两种模式都会启动，单实例对外统一经 `router`（`ROUTER_PORT`，默认 8080）暴露 OpenAI 兼容 API；`single` 引擎只监听内部端口 `S_PORT`（模板默认 8300），两者不能相同。PD 专用的 `kv-master` / `prefill` / `decode` 位于 `profiles: ["pd"]` 下，不会启动；`kv-meta` 的 profile 是 `["pd", "single"]`，且 `single` 显式 `depends_on` 它，因此单实例模式仍会启动 `kv-meta`（即使 `S_KV_TRANSFER_CONFIG` 留空）。

## 切换步骤

```bash
make init HOST=node1 MODE=single
# 编辑 hosts/node1/.env、runtime.env、host.yaml
make check HOST=node1
make args HOST=node1      # 自动选择 single 服务
make up HOST=node1        # 大模型可增加 UP_TIMEOUT=3600
```

将已有 PD 主机切换为单实例时，先将 `STACK_MODE` 改为 `single`，再从 `hosts/.env.example` 补充 `S_*` 段（`check.py` 会按模式检查必填键），然后依次执行 `make down` 与 `make up`，避免旧 P/D 容器继续占用设备。

如果已有单实例主机之前把 `S_PORT` 设为 8080（旧的直连模式），接入 router 后需要把 `S_PORT` 改为内部端口（例如 8300），保留 `ROUTER_PORT=8080` 作为对外入口；`make check` 会检查端口重复并报错。

## 与 PD 模式的差异

| 项目 | PD 模式 | 单实例模式 |
|---|---|---|
| 入口 | `router:8080` | `router:8080`（两种模式一致；`single` 引擎监听内部 `S_PORT=8300`） |
| 推理进程 | prefill + decode | 单个 vLLM 进程（prefill/decode 聚合） |
| KV 基础设施 | Mooncake + MemCache | 可选：MemCache KV 池（`kv_both`）；`kv-meta` MetaService 总是随 `single` 启动 |
| NPU | P/D 各一组 | `S_NPUS` 指定，通常为 8 卡 |
| 参数前缀 | `P_` / `D_` | `S_`（覆盖 `COMMON_`） |

## 参考配置：Qwen3.8-Flash-Next（8×32GB）

Qwen3.8-Flash-Next 由 125B 骨干与 51B Engram（PLE）表组成，单实例 TP8 才能容纳，因此不适合 1P1D。以下配置以 `Eco-Tech/Qwen3.8-Flash-Next-w4a8` 为例。

资源估算：

- 完整 checkpoint 约 180.9 GiB。
- Engram/PLE 在该 checkpoint 中为 BF16（128 个 shard × `[2,500,012, 160]`），约 95.4 GiB。
- 扣除 Engram 后的骨干、vision 与 MTP 约 85.5 GiB。

PD 分离要求 P 与 D 各自加载一份完整骨干，并各保留一份 Engram。4+4 分卡时每侧仅有 128 GB 显存，扣除约 91.8 GB 权重后仅剩约 36 GB 用于 KV、激活与计算图；宿主机内存也需准备两份约 95.4 GiB。因此 32G×8 环境建议使用单实例 TP8；如需 PD，至少准备两台 8 卡机器。

```bash
# hosts/node1/.env
STACK_MODE=single
# 按模型选择支持它的镜像（见文末「镜像与版本」；也可在 versions.env 中统一指定）
VLLM_IMAGE=ascendai/vllm-ascend:v0.32.0rc1-openeuler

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

S_PORT=8300
ROUTER_PORT=8080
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
STOP_GRACE=240s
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
- **additional-config**：`s-additional.json.example` 提供 A2/A3 单实例模板（shared expert DP、FlashComm1、CPU 绑定、关闭 fused MC2 等）。A3 可将 `enable_static_kernel` 改为 `true`。在 vLLM 0.32 基线的 Qwen4Exp HC 上不支持 sequence-parallel MoE，而 Ascend 上的 `enable_flashcomm1` 即 SP MoE 开关；`TP8 + EP` 时必须保持 `enable_flashcomm1: false`，否则会报 `Qwen4Exp HC does not support sequence-parallel MoE`（当前仓库默认镜像已升级到 nightly/vLLM 0.34，迁移该模型前需重新验证）。
- **KV 池**：`S_KV_TRANSFER_CONFIG` 指向 `kv-single.json`，采用官方 KV Cache Pool 的 PD-Mixed 用法：`AscendStoreConnector` + `kv_role=kv_both` + `backend=memcache`。单实例模式总是启动 `kv-meta`（MetaService，profile `["pd", "single"]` 且 `single` 依赖它），`mmc-local.conf` 的 `world_size` 不应小于 TP，池大小约为 `rank 数 × dram.size`（例如 8 × 64GB = 512GB）。不需要池时将 `S_KV_TRANSFER_CONFIG` 置空（`kv-meta` 仍会运行）。
- **/dev/shm**：单实例模式同样使用 `mmc-shm`。启用 KV 池时需按池大小预留容量（例如 512GB 池配 `MMC_SHM_SIZE=640g`）；不启用池时约 `128g` 即可。tmpfs 按实际写入计费，上限较大不会立即占用内存。
- **A2 上的 Union GBSA**：部分 vllm-ascend 版本将 Qwen4Exp prefill 切换到 Union GBSA，依赖 `QsaUnionInputs` 算子。该算子仅注册于 `ascend950` / `ascend910_93`，A2（`ascend910b`）镜像中不可用，会报 `aclnnQsaUnionInputs or aclnnQsaUnionInputsGetWorkspaceSize not in libopapi.so`。A2 环境需在 additional-config 中设置 `"enable_qsa_union_prefill": false`，并使用包含对应修复的 vllm-ascend 分支；A3/A5 可保持默认。
- **DFlash2**：A2 环境需谨慎使用。文档推荐的 `num_speculative_tokens=6/8` 可能触发上游 QSA ring 断言（capacity 12 无法整除 block 512），只能降至 4；实测 K=4 相比 MTP 慢 21%–32%。A2 环境建议保持 `DRAFT=`、`SPEC_METHOD=qwen3_5_mtp`、`SPEC_TOKENS=3`。
- **镜像与版本**：Qwen3.8-Flash-Next 需要 vllm-ascend `v0.26.0rc` 以上，推荐使用含 `v0.32.0rc` 或对应修复的镜像（可按上例覆盖 `VLLM_IMAGE`；仓库默认 `versions.env` 为 nightly/vLLM 0.34，迁移该模型前需重新验证）。不要使用运行 Qwen3.6/3.8-27B 的旧镜像直接启动。
