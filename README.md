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
root 阶段，然后 `setpriv` 降权到专用 `vllm` 服务账号。root 阶段做四件事：

1. **给 `ENGINE_UID` 补 `/etc/passwd`/`/etc/group` 条目**（容器内，镜像里只有
   root 等账号）。HCCP 的 `NetCommGetSelfHome()` 用 `getpwuid(getuid())` 取运行
   用户，查不到直接返回 `-EINVAL`，HCCL 随后报 `ra init failed,return[19]
   devicePhyId_[0], nicPosition[0]` / `hcclGetRootInfo ... error code is 19`
   （与 vllm-ascend#9490 一致；`USER`/`HOME` 环境变量不顶用，必须能解析 UID）。
2. chown 镜像自带的 `/vllm-workspace`、`/root`、`/workspace` 给
   `ENGINE_UID:ENGINE_GID`，否则降权后 `git checkout` 和缓存写入失败。
3. `chmod -R a+rX /usr/local/Ascend/cann-*/opp/vendors`：QLI 等 vendor op 库在
   `LD_LIBRARY_PATH` 里，镜像里目录是 750 root，非 root 读不到会 EACCES。
4. 建 `/ascend/log` 并 chown：CANN 默认日志目录，非 root 无法在 `/` 下新建。
5. 容器内 `/etc/hccn.conf`：宿主机 `/etc/hccn.conf` 是 `root:root 640`，
   Mooncake AdxlEngine/HIXL `GetDeviceIp` 要读，非 root 打不开会报
   `Failed to open file:/etc/hccn.conf` → `AdxlEngine ... status: 503900`。
   compose 把它只读挂到 `/etc/hccn.conf.host`，root 阶段复制成容器内 0644 的
   `/etc/hccn.conf`（不改宿主机文件属主/权限）。

宿主机配置 `hosts/<h>/.env`：`ENGINE_UID=1500`（专用 vllm 账号）+
`ENGINE_GID=<宿主机 HwHiAiUser 组 id>`。

GID 用 HwHiAiUser 的原因：`/dev/davinci*` 是 HwHiAiUser 660，降权进程靠它开
NPU 设备；同时 `${CACHE_ROOT}` 下的编译产物（triton/vllm/torch_extensions/
static-kernel）属主为 vllm:HwHiAiUser 且组可写（umask 002），部署用户都在
HwHiAiUser 组里，`rm -rf` 直接生效，不需要 sudo，也不需要借 root 容器兜底。

缓存复用：缓存键不含运行 uid，缓存目录都是宿主机 bind mount（`/root/.cache`、
`/workspace/static_kernel_compile_outputs`），容器重建后仍在。root 阶段
`chown -R /root /workspace` 会跨过 bind mount 把以前 root 属主的缓存一起改成
vllm 所有，并 `chmod -R g+rwX` 两个缓存目录，因此从 root 切到 vllm 后旧缓存
仍可读写复用（只有编译戳变化才清）。`.vllm-ascend-compile-sha` 也保持
`664 vllm:HwHiAiUser`，宿主 `check.py` 和容器内探针都能写。
不需要额外 capabilities（`cap_add: IPC_LOCK` 保持原样）。

账号创建是自动的：`make init` 生成配置时探测 HwHiAiUser gid 写入 `ENGINE_GID`
并调 `scripts/setup-vllm-user.sh` 建账号；`check.py`（每次 `make up` 必经）
发现 `ENGINE_UID` 在宿主机没有账号时会就地再建一次（sudo 在终端要密码）。
手动补建：`scripts/setup-vllm-user.sh [uid]`。

注意部署仓库本身要对 vllm 账号可读（`/opt/vllm` 是仓库的只读挂载）：
`chmod -R a+rX ~/vllm-ascend-deploy`。`make init` 生成的 hosts/<host>/ 已自带；
存量目录（rsync 时代建的）权限可能是 750，降权后 `cat kv-p.json` 会
Permission denied。模型目录同理：下载的 `quant_model_weights-*.safetensors`
可能是 0600，降权后加载报 FileNotFoundError；`check.py` 会在 `MODEL`/`DRAFT`
下发现 other 不可读条目时自动 `chmod -R a+rX`。

torch_aot/inductor/npugraph/triton 产物的键不含 vllm-ascend commit，分支一动
就跨 commit 复用，npugraph_ex 会炸 `too many values to unpack`。戳机制兜底：
`check.py`（`make up` 自动经过）解析 `VLLM_ASCEND_BRANCH`（及可选 `VLLM_BRANCH`）
的 HEAD，与 `${CACHE_ROOT}/.vllm-ascend-compile-sha` 比对，不一致就清四个编译
目录并重写戳；ls-remote 失败只警告、不清缓存。`engine/common.sh` 里有同格式的
容器内兜底探针，覆盖 `up-service`/手动 restart 绕开 check 的场景。

## 日志去重

vLLM 每个 TP rank 一个 `Worker_*` 进程，各自打印相同的 INFO/WARNING 日志
（前缀 `(Worker_TPx_EPx pid=...)`），容器日志被刷成 TP 份。`engine/log_dedupe.py`
包在 `vllm serve` 外层（prefill/decode/single 共用）：作为 supervisor 合并
stdout/stderr 按行转发、转发 SIGTERM/SIGINT/SIGHUP、传递子进程退出码；Worker
行去掉前缀与时间戳后按「rank 集合」去重：记录每条消息出现过的 worker 身份
（`Worker_TPx_EPx` / `VllmWorker-N`），每个 rank 只放行首次，同一 rank 反复
打印不会消耗其他 rank 的次数；见到 `LOG_DEDUPE_RANKS`（脚本导出为 effective
TP）个不同 worker 后删除该 key 释放内存，下一阶段再出现同样的行重新输出；
永不凑齐全部 rank 的唯一行由 65536 条 LRU 上限兜底。`ERROR`/`CRITICAL`/
Traceback/`*Error*`/`*Exception*` 永不抑制（报错时各 rank 的消息都保留）。

去重前的全量原始行另落盘到 `${CACHE_ROOT}/vllm-logs/raw-<role>-<pid>.log`
（容器内 `/root/.cache/vllm-logs`，宿主可见、容器重建后仍在），单文件超
100MB 轮转一份 `.1`。`LOG_DEDUPE_RAW_DIR` 可改目录，置空关闭落盘；只有
stdout 受去重影响。stdout 另外过滤两类噪音（raw 日志仍全量保留）：第三方库的
Python `FutureWarning`（torch_npu 导入时插入 once/FutureWarning 过滤器会盖掉
`PYTHONWARNINGS=ignore::FutureWarning`）和部署侧 `VLLM_*` 配置变量触发的
`Unknown vLLM environment variable detected` 警告。

root 阶段还会建 `/home/vllm`（CANN 日志 `~/ascend/log` 的父目录，否则会报
`[LOG_WARNING] can not create directory ... /home/vllm/ascend/log`）和
`/var/log/memfabric_hybrid`（MemCache ptracer，否则 errno 13）。

FutureWarning 刷屏（triton/cann 弃用提示）在 `env/common.env` 用
`PYTHONWARNINGS=ignore::FutureWarning` 压掉。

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
