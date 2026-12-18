# vLLM Ascend 单机部署骨架

本项目提供基于 Docker Compose 的 vLLM Ascend 单机部署骨架，支持两种模式：

- **PD 模式（默认）**：Prefill / Decode 分离（1P1D），请求经 PD shim 编排，KV 缓存由 Mooncake 与 MemCache 组成分层池。
- **单实例模式**：Prefill 与 Decode 在同一 vLLM 进程中完成，经统一 router 暴露 OpenAI 兼容 API，适用于无法在 1P1D 拓扑中容纳的大模型。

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
#    单实例还需配置 s-additional.json / engram.json / kv-single.json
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

`make up` 会根据 `STACK_MODE` 启动对应 profile。两种模式都启动 `router` 作为唯一对外入口（`ROUTER_PORT`，默认 8080）；PD 模式等待 prefill/decode 就绪，单实例模式等待 `kv-meta` 与 `single` 就绪，同时等待 router 的 `/healthcheck`。默认最长等待 30 分钟。单实例的 `S_PORT` 是引擎内部端口（模板默认 8300），客户端统一访问 `ROUTER_PORT`。

完整的前置条件、命令说明与运行约束见 [运行与维护](docs/operations.md)。

## 本地测试

测试按模块领域组织在 `tests/<module>/{unit,integration}/`，纯 CPU 运行，不依赖真实 NPU、Docker 或外部网络：

```bash
python -m pip install -r requirements-test.txt
make test                    # 等价于 python -m pytest -q tests
# 或使用已有虚拟环境：
/path/to/venv/bin/python -m pytest -q tests
```

CI 使用 `.github/workflows/ci.yml`，在纯 CPU runner 上运行 pytest、Python 编译检查、shell 语法检查与 YAML 校验。测试结构、依赖注入接口与静态检查命令见 [架构与仓库结构](docs/architecture.md)「可测试性与依赖注入」及 [运行与维护](docs/operations.md)「本地测试与校验」。

## 缓存属主与编译缓存探针

引擎/router 容器不再以 root 运行最终进程：`engine/root_init.sh` 在容器内做
root 阶段，然后 `setpriv` 降权到专用 `vllm` 服务账号。root 阶段做以下事情：

1. **校验 `ENGINE_UID`/`ENGINE_GID` 为非零数字，并给 `ENGINE_UID` 补
   `/etc/passwd`/`/etc/group` 条目**（容器内，镜像里只有 root 等账号）。若镜像
   里该 uid 已被别的账号占用则直接失败。HCCP 的 `NetCommGetSelfHome()` 用
   `getpwuid(getuid())` 取运行用户，查不到直接返回 `-EINVAL`，HCCL 随后报
   `ra init failed,return[19] devicePhyId_[0], nicPosition[0]` /
   `hcclGetRootInfo ... error code is 19`（与 vllm-ascend#9490 一致；
   `USER`/`HOME` 环境变量不顶用，必须能解析 UID）。
2. 把镜像自带的 `/vllm-workspace`、`/root`、`/workspace` 的**目录**属主改成
   `ENGINE_UID:ENGINE_GID`（`find -xdev -type d`，只改目录，避免 overlayfs 对
   2G+ 镜像文件 copy-up 导致启动数分钟；配置了 `VLLM_ASCEND_BRANCH`/
   `VLLM_BRANCH` 时额外递归 chown 对应仓库的 `.git` 目录，因为 git fetch 会
   原地重写 `.git/FETCH_HEAD`），并给顶层目录 `u+rwx`；降权后 git checkout /
   Python 原子替换 / 缓存写入可正常工作。
3. `chmod -R a+rX /usr/local/Ascend/cann-*/opp/vendors`：QLI 等 vendor op 库在
   `LD_LIBRARY_PATH` 里，镜像里目录是 750 root，非 root 读不到会 EACCES。
4. 建 `/ascend/log`、`/home/vllm/ascend/log`（CANN 日志 `~/ascend/log` 的父
   目录，否则 `[LOG_WARNING] can not create directory`）、
   `/var/log/memfabric_hybrid`（MemCache ptracer，否则 errno 13）并 chown。
5. 容器内 `/etc/hccn.conf`：宿主机 `/etc/hccn.conf` 是 `root:root 640`，
   Mooncake AdxlEngine/HIXL `GetDeviceIp` 要读，非 root 打不开会报
   `Failed to open file:/etc/hccn.conf` → `AdxlEngine ... status: 503900`。
   compose 把它只读挂到 `/etc/hccn.conf.host`，root 阶段复制成容器内 0644 的
   `/etc/hccn.conf`（不改宿主机文件属主/权限）。
6. 宿主机 bind 的缓存目录 `/root/.cache`、`/workspace/static_kernel_compile_outputs`：
   只处理引擎实际使用的子目录（triton/vllm/torch_extensions/static-kernel/
   vllm-logs/vllm-ascend/vllm-profiles/pd-capture/tiktoken，不动 modelscope/
   huggingface/bak-* 等），子目录顶层尚未归 vllm 时递归 `chown`（兼容以前
   root 跑的旧缓存），并且始终 `chmod -R g+rwX`；router 的 `/tmp/pd_capture`
   （宿主 `${CACHE_ROOT}/pd-capture`）同样修正属主和组可写。
7. 宿主机 bind 的 `/dev/hugepages`（MemCache host_shm 2M 大页目录）：降权前
   幂等 `chown ENGINE_UID:ENGINE_GID` + `chmod 0770` 兜底，确保 vllm 用户可
   创建/读写 `/dev/hugepages/memfabric_hybrid_*`；宿主持久权限与
   `HUGEPAGES_REQUIRED` 校验、残留清理见 [运行与维护](docs/operations.md)
   「MemCache host_shm 大页」。

宿主机配置 `hosts/<h>/.env`：`ENGINE_UID=1500`（专用 vllm 账号）+
`ENGINE_GID=<宿主机 HwHiAiUser 组 id>`。`check.py` 会校验 `ENGINE_GID` 确实
是宿主机 `HwHiAiUser` 组、`vllm` 账号 uid 匹配、当前部署用户在
`HwHiAiUser` 组里；`setup-vllm-user.sh` 在名字/uid 冲突时返回非零（不再静默
成功），并支持上次只建了组的中断后重试。

GID 用 HwHiAiUser 的原因：`/dev/davinci*` 是 HwHiAiUser 660，降权进程靠它开
NPU 设备；同时 `${CACHE_ROOT}` 下的编译产物（triton/vllm/torch_extensions/
static-kernel）属主为 vllm:HwHiAiUser 且组可写（umask 002），部署用户都在
HwHiAiUser 组里，`rm -rf` 直接生效，不需要 sudo，也不需要借 root 容器兜底。

缓存复用：缓存键不含运行 uid，缓存目录都是宿主机 bind mount（`/root/.cache`、
`/workspace/static_kernel_compile_outputs`），容器重建后仍在。root 阶段对
已知缓存子目录做属主迁移（子目录顶层不是 vllm 时才递归 chown）和
`chmod -R g+rwX`，因此从 root 切到 vllm 后旧缓存仍可读写复用（只有编译戳变化才清）。
`.vllm-ascend-compile-sha` 保持 `664`、组为 `HwHiAiUser`，宿主 `check.py` 和
容器内探针都能写。

权限说明：`engine/root_init.sh` 的 root 阶段结束后，`setpriv` 会把进程的
permitted/effective/ambient capabilities 全部清空（容器 `/proc/1/status`
`CapEff=0`），因此 compose 里的 `cap_add: IPC_LOCK` 不会传给最终 vllm/router
进程；实际生效的是 memlock ulimit（`-1`）以及主 gid=`HwHiAiUser` 的设备/缓存
组权限。MemCache 想要的 nice -5（需 `CAP_SYS_NICE`）等告警属于预期可忽略项。

账号创建是自动的：`make init` 生成配置时探测 HwHiAiUser gid 写入 `ENGINE_GID`
并调 `scripts/setup-vllm-user.sh` 建账号；`check.py`（每次 `make up` 必经）
发现 `ENGINE_UID` 在宿主机没有账号时会就地再建一次（sudo 在终端要密码）。
手动补建：`scripts/setup-vllm-user.sh [uid]`。

注意部署仓库本身要对 vllm 账号可读（`/opt/vllm` 是仓库的只读挂载）。
`make init` 生成的 hosts/<host>/ 会 `chgrp HwHiAiUser` + `g+rX,o-rwx`（部署
用户不在该组时兜底 `a+rX`）；存量配置若仍是 0600，`check.py` 会自动把
hosts/<host>/、`env/`、`engine/`、`shim/` 补成 `HwHiAiUser` 组可读，补不了则
报错。模型目录同理：下载的 `quant_model_weights-*.safetensors` 可能是 0600，
`check.py` 会检查 `MODEL_ROOT`、中间父目录、模型目录自身及整棵树（拒绝符号
链接逃逸出 `MODEL_ROOT`），发现缺读/遍历位时补 `a+rX`，chmod 失败会报错。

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
stdout/stderr 按行转发、转发 SIGTERM/SIGINT/SIGHUP、传递子进程退出码。对
**所有**输出行（不只带 `(Worker_TP...)` 前缀的行——vllm-ascend logger、C++
组件日志、tqdm 进度条没有 worker 前缀）统一去重：去掉进程前缀/时间戳/pid-tid，
把 rank/TP/EP/NPU 编号、耗时/显存/端口等数字折叠成 `N` 得到归一化 key；首次
出现输出，重复行抑制。key 放在 65536 条有界 LRU（`MAX_SEEN`，内存恒定），
不再在见到第 rank 次时删除 key（否则反复打印的行会在下一轮重新漏出，且无前缀
日志没有 rank 标识）。tqdm 进度条从 stdout 过滤（raw 保留）；`ERROR`/
`CRITICAL`/Traceback/`*Error*`/`*Exception*`、访问/请求日志与吞吐统计永远
原样输出。

去重前的全量原始行另落盘到 `${CACHE_ROOT}/vllm-logs/raw-<role>-<pid>.log`
（容器内 `/root/.cache/vllm-logs`，宿主可见、容器重建后仍在），单文件超
100MB 轮转一份 `.1`。`LOG_DEDUPE_RAW_DIR` 可改目录，置空关闭落盘；只有
stdout 受去重影响。stdout 另外过滤两类噪音（raw 日志仍全量保留）：第三方库的
Python `FutureWarning`（torch_npu 导入时插入 once/FutureWarning 过滤器会盖掉
`PYTHONWARNINGS=ignore::FutureWarning`）和部署侧 `VLLM_*` 配置变量触发的
`Unknown vLLM environment variable detected` 警告。

FutureWarning（triton/torch_npu 弃用提示）的 `PYTHONWARNINGS=ignore::FutureWarning`
仍保留在 `env/common.env`，但 torch_npu 导入时会在过滤器头部插入
`once/FutureWarning` 把环境变量的过滤盖掉，所以实际由 `log_dedupe.py` 在
stdout 过滤 `FutureWarning` 行及其源码行（raw 日志保留全量）。

## 文档

- [架构与仓库结构](docs/architecture.md)：统一网关、PD / 单实例拓扑、接口契约与目录说明。
- [日志与监控](docs/logging.md)：引擎与 gateway 日志格式、字段口径、指标、调试 capture 与后续监控接入点。
- [配置参考](docs/configuration.md)：环境变量层级、参数命名约定、源码分支切换、额外 Python 包、additional-config 与 KV 连接器。
- [单实例部署](docs/single-instance.md)：模式切换、与 PD 的差异，以及 Qwen3.8-Flash-Next 参考配置。
- [性能诊断与测量记录](docs/performance.md)：指标采集、图覆盖、算子 trace、现场取证与历史测量记录。
- [运行与维护](docs/operations.md)：前置条件、常用命令、启动/关闭语义、关键运行约束与推送前检查。
- [故障排查](docs/troubleshooting.md)：常见故障现象与排查方向。
- [已知限制与设计取舍](docs/design.md)：适用范围、已知限制与设计决策。

## License

本项目使用 MIT License，详见 `LICENSE`。
