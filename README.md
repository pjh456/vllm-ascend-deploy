# vLLM Ascend 单机部署骨架

本项目提供基于 Docker Compose 的 vLLM Ascend 单机部署骨架，支持两种模式：

- **PD 模式（默认）**：Prefill / Decode 分离（1P1D），请求经 PD shim 编排，KV 缓存由 Mooncake 与 MemCache 组成分层池。
- **单实例模式**：Prefill 与 Decode 在同一 vLLM 进程中完成，直接暴露 OpenAI 兼容 API，适用于无法在 1P1D 拓扑中容纳的大模型。

设计目标：一进程一容器、环境变量驱动启动参数、事件驱动健康检查、主机配置与仓库分离。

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
#    可叠加 xlite.json 等额外配置（见 docs/configuration.md）
#    mmc-local.conf / mmc-meta.conf

# 3. 校验配置
make check HOST=node1

# 4. 预览最终启动参数（不启动推理）
make args HOST=node1
make args HOST=node1 SERVICE=decode

# 5. 启动
make up HOST=node1

# 6. 查看状态
make ps HOST=node1
make logs HOST=node1
```

`make up` 会根据 `STACK_MODE` 启动对应 profile。PD 模式需等待 prefill 与 decode 的 `/health` 均通过后才启动 router，默认最长等待 30 分钟；单实例模式仅等待 `single` 的 `/health`。

完整的前置条件、命令说明与运行约束见 [运行与维护](docs/operations.md)。

## 缓存属主与编译缓存探针

引擎/router 容器不再以 root 运行最终进程：`engine/root_init.sh` 在容器内做
root 阶段（chown 镜像自带的 `/vllm-workspace`、`/root`、`/workspace`），然后
`setpriv` 降权到专用 `vllm` 服务账号。宿主机一次性初始化：

```bash
scripts/setup-vllm-user.sh    # 创建 vllm 用户（uid 1500）
# 然后 hosts/<h>/.env：
#   ENGINE_UID=1500
#   ENGINE_GID=<宿主机 HwHiAiUser 组 id>
```

GID 用 HwHiAiUser 的原因：`/dev/davinci*` 是 HwHiAiUser 660，降权进程靠它开
NPU 设备；同时 `${CACHE_ROOT}` 下的编译产物（triton/vllm/torch_extensions/
static-kernel）属主为 vllm:HwHiAiUser 且组可写（umask 002），部署用户都在
HwHiAiUser 组里，`rm -rf` 直接生效，不需要 sudo，也不需要借 root 容器兜底。

账号创建是自动的：`make init` 生成配置时探测 HwHiAiUser gid 写入 `ENGINE_GID`
并调 `scripts/setup-vllm-user.sh` 建账号；`check.py`（每次 `make up` 必经）
发现 `ENGINE_UID` 在宿主机没有账号时会就地再建一次（sudo 在终端要密码）。
手动补建：`scripts/setup-vllm-user.sh [uid]`。

注意部署仓库本身要对 vllm 账号可读（`/opt/vllm` 是仓库的只读挂载）：
`chmod -R a+rX ~/vllm-ascend-deploy`。`make init` 生成的 hosts/<host>/ 已自带；
存量目录（rsync 时代建的）权限可能是 750，降权后 `cat kv-p.json` 会
Permission denied。

torch_aot/inductor/npugraph/triton 产物的键不含 vllm-ascend commit，分支一动
就跨 commit 复用，npugraph_ex 会炸 `too many values to unpack`。戳机制兜底：
`check.py`（`make up` 自动经过）解析 `VLLM_ASCEND_BRANCH`（及可选 `VLLM_BRANCH`）
的 HEAD，与 `${CACHE_ROOT}/.vllm-ascend-compile-sha` 比对，不一致就清四个编译
目录并重写戳；ls-remote 失败只警告、不清缓存。`engine/common.sh` 里有同格式的
容器内兜底探针，覆盖 `up-service`/手动 restart 绕开 check 的场景。

## 文档

- [架构与仓库结构](docs/architecture.md)：PD / 单实例拓扑、PD Proxy 实现与目录说明。
- [配置参考](docs/configuration.md)：环境变量层级、参数命名约定、源码分支切换、额外 Python 包、additional-config 与 KV 连接器。
- [单实例部署](docs/single-instance.md)：模式切换、与 PD 的差异，以及 Qwen3.8-Flash-Next 参考配置。
- [性能诊断与测量记录](docs/performance.md)：指标采集、图覆盖、算子 trace、现场取证与历史测量记录。
- [运行与维护](docs/operations.md)：前置条件、常用命令、启动/关闭语义、关键运行约束与推送前检查。
- [故障排查](docs/troubleshooting.md)：常见故障现象与排查方向。
- [已知限制与设计取舍](docs/design.md)：适用范围、已知限制与设计决策。

## License

本项目使用 MIT License，详见 `LICENSE`。
