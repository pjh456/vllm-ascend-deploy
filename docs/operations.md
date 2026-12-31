# 运行与维护

本文档描述部署前置条件、常用命令、启动与关闭语义、权限与缓存运维、关键运行约束、本地校验与推送前检查。系统架构见 [架构与仓库结构](architecture.md)，配置项见 [配置参考](configuration.md)，日志与监控见 [日志与监控](logging.md)。

## 前置条件

- 单机 Ascend 910B（8 卡），CANN 与 driver 已正确安装，`npu-smi info` 输出正常。
- 宿主机存在 `HwHiAiUser` 组与 `/etc/hccn.conf`，部署用户属于 `HwHiAiUser` 组；`make init` / `check.py` 会创建并校验专用 `vllm` 服务账号（`ENGINE_UID`，默认 1500）与设备/缓存权限，详见下文「权限、账号与缓存」。
- Docker Engine 与 Compose v2.20+（需要 `start_interval` 与 `depends_on: service_healthy`）。
- vLLM Ascend 镜像，版本记录在 `versions.env`（可由 `hosts/<host>/.env` 中的 `VLLM_IMAGE` 覆盖）。
- 模型权重；使用投机解码时还需对应的 draft 模型。单实例大模型（如 Qwen3.8-Flash-Next）另有宿主内存要求，见 [单实例部署](single-instance.md)。

## 常用命令

| 命令 | 作用 |
|---|---|
| `make init HOST=node1 [MODE=single]` | 从 `*.example` 生成 `hosts/<host>/` 与 `versions.env`，并探测 `ENGINE_GID`、创建 `vllm` 账号 |
| `make check HOST=node1` | 校验路径、端口、JSON、TP/world_size 一致性、权限/大页/编译缓存与 `compose config`（按 `STACK_MODE`） |
| `make args HOST=node1 [SERVICE=decode]` | 以 `DRY_RUN=1` 打印最终启动参数；PD 默认 `prefill`，单实例默认 `single` |
| `make up HOST=node1 [UP_TIMEOUT=1800]` | 清理大页残留并执行 `check` 后按 `STACK_MODE` 启动对应 profile，等待健康检查 |
| `make down HOST=node1` | 停止并移除当前项目在 `pd`/`single` 两种 profile 下的容器（切换 `STACK_MODE` 后也能清掉旧模式容器），删除 `mmc-shm` 卷并清理 `/dev/hugepages` 残留 |
| `make clean-hugepages HOST=node1` | 仅清理 `/dev/hugepages/memfabric_hybrid_*` 残留（存在运行中容器挂载时自动跳过） |
| `make logs HOST=node1` | 跟踪日志 |
| `make ps HOST=node1` | 查看状态 |
| `make up-service HOST=node1 SERVICE=router` | 仅重建单个服务，不处理依赖服务 |
| `make restart-service HOST=node1 SERVICE=router` | 仅重启单个服务，不重新读取配置 |
| `make router HOST=node1` | 重建 router 服务 |
| `make perf HOST=node1 ARGS="warmup / bench / sweep / profile / collect / logstats ..."` | 性能诊断入口（直连引擎内部端口），详见 [性能诊断与测量记录](performance.md) |
| `make test` | 运行纯 CPU 测试套件 |
| `make install-unit` | 渲染并安装 systemd 单元（需要 sudo） |

`HOST` 可以包含点号（例如 `1.2`），Makefile 会自动将项目名转换为合法形式（`vllm-1-2`）。`MODE` 默认读取 `hosts/<host>/.env` 的 `STACK_MODE`，也可在命令行覆盖。

## 启动与关闭语义

- 引擎服务（prefill / decode / single）使用 `restart: "no"`，崩溃后停止，不会无限重启；需要开机自启时使用 `systemd/vllm-stack@.service`。
- 基础设施与 router 使用 `restart: unless-stopped`，可在秒级启动并独立重启。router/gateway 在 PD 与 single 模式都运行；`kv-meta` 的 profile 为 `["pd", "single"]` 且 `single` 显式 `depends_on` 它，因此单实例模式总是启动 `kv-meta`（即使不配置 KV 池）；`kv-master` 只在 PD 模式启动。
- 引擎服务启用 compose `init: true`：Docker 注入的 init（tini）作为容器 `PID 1` 回收孤儿进程并转发信号；入口链最终 `exec python3 log_dedupe.py -- vllm serve ...`，由 `log_dedupe.py` 作为轻量 supervisor 合并/去重日志、转发 SIGTERM/SIGINT/SIGHUP 给 vLLM 子进程并传递退出码（`docker stop` 信号经 tini → `log_dedupe.py` → vLLM 转发）。日志行为见 [日志与监控](logging.md)。
- `env/common.env` 为引擎设置 `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=60`：仅给 EngineCore/Worker 收到 SIGTERM 后的清理宽限，不改变默认 `--shutdown-timeout=0`（立即 abort 在途请求）的语义。引擎 `stop_grace_period` 默认 240 秒（`${STOP_GRACE:-240s}`），必须大于内部清理宽限；`router`、`kv-meta`、`kv-master` 为 30 秒。
- 使用 `systemd/vllm-stack@.service` 时，单元内 `TimeoutStopSec=300` 需不小于 `STOP_GRACE` + 余量；修改单元文件后需重新执行 `make install-unit` 并 `systemctl daemon-reload`。
- `make up` 依次执行 `scripts/cleanup-hugepages.sh`、`scripts/check.py`、`docker compose config -q`、`docker compose up -d --wait --wait-timeout $(UP_TIMEOUT)`；`UP_TIMEOUT` 默认 1800 秒（30 分钟）。
- 健康检查：
  - `prefill` / `decode`：`curl 127.0.0.1:<port>/health`
  - `single`：`curl 127.0.0.1:${S_PORT}/health`（引擎内部端口，模板默认 8300；compose 未设时回退 8300）
  - `router`：`curl http://${BIND_IP}:${ROUTER_PORT}/health` 或 `/healthcheck`（两者同一响应，就绪 200，否则 503）；响应包含 `status`、`mode`、`backends`、`active_requests`、`total_requests` 及各拓扑兼容字段。也可用 `/v1/models` 探活
  - `start_interval` 默认 10s（`HEALTH_START_INTERVAL`）、`interval` 默认 15s（`HEALTH_INTERVAL`）：端口就绪后转为健康；`start_period` 默认 30m（`HEALTH_MAX_WAIT`），仅作为告警上限。
  - `single` 通过 `depends_on: condition: service_healthy` 等待 `kv-meta`；`router` 启动后自行轮询后端 `/v1/models` 判断就绪，不依赖具体引擎服务，后端连续失败达到 `PD_BACKEND_FAILURES_BEFORE_DOWN`（默认 2）次才摘除、恢复后自动重新服务；`make up --wait` 同时等待引擎与 router 健康。
  - 监控接口：`GET http://${BIND_IP}:${ROUTER_PORT}/monitor/active`、`/monitor/requests`、`/monitor/events`、`/monitor/backends`、`/monitor/vllm/{role}/metrics`；设置 `PD_MONITOR_TOKEN` 后需 `Authorization: Bearer <token>`。详见 [日志与监控](logging.md)。

## 权限、账号与缓存

### 降权与服务账号

引擎/router 容器不再以 root 运行最终进程：`engine/root_init.sh` 在容器内做 root 阶段，然后通过 `setpriv` 降权到专用 `vllm` 服务账号（`ENGINE_UID:ENGINE_GID`）。

- 宿主机配置 `hosts/<host>/.env`：`ENGINE_UID=1500`（专用 `vllm` 账号）+ `ENGINE_GID=<宿主机 HwHiAiUser 组 id>`。`check.py` 会校验 `ENGINE_GID` 确实指向宿主机 `HwHiAiUser` 组、`vllm` 账号 uid 匹配、当前部署用户属于 `HwHiAiUser` 组。
- `scripts/setup-vllm-user.sh` 在账号名或 uid 冲突时返回非零（不再静默成功），并支持上次只建了组的中断后重试。账号创建是自动的：`make init` 生成配置时探测 `HwHiAiUser` gid 写入 `ENGINE_GID` 并调用该脚本；`check.py`（每次 `make up` 必经）发现 `ENGINE_UID` 在宿主机没有账号时会就地再建一次（sudo 在终端要密码）。手动补建：`scripts/setup-vllm-user.sh [uid]`。
- GID 使用 `HwHiAiUser` 的原因：`/dev/davinci*` 是 `HwHiAiUser` 660，降权进程靠它打开 NPU 设备；同时 `${CACHE_ROOT}` 下的编译产物（triton/vllm/torch_extensions/static-kernel）属主为 `vllm:HwHiAiUser` 且组可写（umask 002），部署用户都在 `HwHiAiUser` 组里，`rm -rf` 直接生效，不需要 sudo，也不需要借 root 容器兜底。
- 权限说明：`engine/root_init.sh` 的 root 阶段结束后，`setpriv` 会把进程的 permitted/effective/ambient capabilities 全部清空（容器 `/proc/1/status` `CapEff=0`），因此 compose 里的 `cap_add: IPC_LOCK` 不会传给最终 vllm/router 进程；实际生效的是 memlock ulimit（`-1`）以及主 gid=`HwHiAiUser` 的设备/缓存组权限。MemCache 想要的 nice -5（需 `CAP_SYS_NICE`）等告警属于预期可忽略项。
- 部署仓库本身必须对 vllm 账号可读（`/opt/vllm` 是仓库的只读挂载）。`make init` 生成的 `hosts/<host>/` 会 `chgrp HwHiAiUser` + `g+rX,o-rwx`（部署用户不在该组时兜底 `a+rX`）；存量配置若仍是 0600，`check.py` 会自动把 `hosts/<host>/`、`env/`、`engine/`、`shim/` 补成 `HwHiAiUser` 组可读，补不了则报错。
- 模型目录同理：下载的 `quant_model_weights-*.safetensors` 可能是 0600，`check.py` 会检查 `MODEL_ROOT`、中间父目录、模型目录自身及整棵树（拒绝符号链接逃逸出 `MODEL_ROOT`），发现缺读/遍历位时补 `a+rX`，chmod 失败会报错。

### root_init 阶段

`engine/root_init.sh` 以 root 启动时按顺序执行：

1. **校验 `ENGINE_UID`/`ENGINE_GID` 为非零数字，并给 `ENGINE_UID` 补 `/etc/passwd`/`/etc/group` 条目**（容器内，镜像里只有 root 等账号）。若镜像里该 uid 已被别的账号占用则直接失败。HCCP 的 `NetCommGetSelfHome()` 用 `getpwuid(getuid())` 取运行用户，查不到直接返回 `-EINVAL`，HCCL 随后报 `ra init failed,return[19] devicePhyId_[0], nicPosition[0]` / `hcclGetRootInfo ... error code is 19`（与 vllm-ascend#9490 一致；`USER`/`HOME` 环境变量不顶用，必须能解析 UID）。
2. 把镜像自带的 `/vllm-workspace`、`/root`、`/workspace` 的**目录**属主改成 `ENGINE_UID:ENGINE_GID`（`find -xdev -type d`，只改目录，避免 overlayfs 对 2G+ 镜像文件 copy-up 导致启动数分钟；配置了 `VLLM_ASCEND_BRANCH`/`VLLM_BRANCH` 时额外递归 chown 对应仓库的 `.git` 目录，因为 git fetch 会原地重写 `.git/FETCH_HEAD`），并给顶层目录 `u+rwx`；降权后 git checkout / Python 原子替换 / 缓存写入可正常工作。
3. `chmod -R a+rX /usr/local/Ascend/cann-*/opp/vendors`：QLI 等 vendor op 库在 `LD_LIBRARY_PATH` 里，镜像里目录是 750 root，非 root 读不到会 EACCES。
4. 建 `/ascend/log`、`/home/vllm/ascend/log`（CANN 日志 `~/ascend/log` 的父目录，否则 `[LOG_WARNING] can not create directory`）、`/var/log/memfabric_hybrid` 与 `/var/log/memcache_hybrid/{logs,ptrace}`（MemCache ptracer/本地日志，否则 errno 13 或 `InitLocalLogger` 失败）并 chown。
5. 容器内 `/etc/hccn.conf`：宿主机 `/etc/hccn.conf` 是 `root:root 640`，Mooncake AdxlEngine/HIXL `GetDeviceIp` 要读，非 root 打不开会报 `Failed to open file:/etc/hccn.conf` → `AdxlEngine ... status: 503900`。compose 把它只读挂到 `/etc/hccn.conf.host`，root 阶段复制成容器内 0644 的 `/etc/hccn.conf`（不改宿主机文件属主/权限）。
6. 宿主机 bind 的缓存/抓包目录：`/root/.cache`、`/workspace/static_kernel_compile_outputs` 及 router 的 `/tmp/pd_capture`、`/tmp/gateway-events` 按「缓存属主」规则修正属主与组权限。
7. 宿主机 bind 的 `/dev/hugepages`（MemCache host_shm 2M 大页目录）：降权前幂等 `chown ENGINE_UID:ENGINE_GID` + `chmod 0770` 兜底，确保 vllm 用户可创建/读写 `/dev/hugepages/memfabric_hybrid_*`；宿主持久权限与 `HUGEPAGES_REQUIRED` 校验、残留清理见下文「关键约束」。
8. `umask 002`、`HOME=/root`（可用 `ENGINE_HOME` 覆盖）后 `exec setpriv --reuid ... --regid ... --clear-groups` 运行真正入口。

### 缓存复用与编译缓存探针

- 缓存键不含运行 uid，缓存目录都是宿主机 bind mount（`/root/.cache` 来自 `${CACHE_ROOT}`，`/workspace/static_kernel_compile_outputs` 来自 `${STATIC_KERNEL_CACHE_DIR:-/data/cache/static-kernel}`），容器重建后仍在。
- root 阶段只处理引擎实际使用的缓存子目录（`triton`、`vllm`、`torch_extensions`、`static-kernel`、`vllm-logs`、`vllm-ascend`、`vllm-profiles`、`pd-capture`、`tiktoken`、`gateway-events`，不动 `modelscope`/`huggingface`/`bak-*` 等）：子目录顶层尚未归 vllm 时递归 `chown`（兼容以前 root 跑的旧缓存），并且始终 `chmod -R g+rwX`；router 的 `/tmp/pd_capture`（宿主 `${CACHE_ROOT}/pd-capture`）同样修正属主和组可写。
- torch_aot/inductor/npugraph/triton 产物的键不含 vllm-ascend commit，分支一动就跨 commit 复用，npugraph_ex 会炸 `too many values to unpack`。戳机制兜底：`check.py`（`make up` 自动经过）解析 `VLLM_ASCEND_BRANCH`（及可选 `VLLM_BRANCH`）的 HEAD，结合 `VLLM_IMAGE` 生成戳 `${CACHE_ROOT}/.vllm-ascend-compile-sha`，与现有戳比对；不一致就清 `${CACHE_ROOT}` 下的 `triton`、`vllm`、`static-kernel`、`torch_extensions` 四个目录（`static-kernel` 是 bind mount source，只清内容不删目录）并重写戳；`ls-remote` 失败只警告、不清缓存。戳文件保持 `664`、组为 `HwHiAiUser`，宿主 `check.py` 和容器内探针都能写。
- `engine/common.sh` 有同格式的容器内兜底探针（`VLLM_IMAGE|vllm-ascend-sha[|vllm-sha]`），覆盖 `up-service`/手动 restart 绕开 `check.py` 的场景：清 `/root/.cache/{triton,vllm,torch_extensions}` 和 `/workspace/static_kernel_compile_outputs` 的内容并写戳。

## 关键约束

1. **KV 池依赖共享的 `/dev/shm`**
   `compose.yaml` 声明 tmpfs 卷 `mmc-shm`，同时挂载到 prefill 与 decode 的 `/dev/shm`。若 P/D 使用独立的 `/dev/shm`，decode 无法命中 prefill 写入池中的 segment。池大小等于 rank 数 × `mmc-local.conf` 中的 `dram.size`，`MMC_SHM_SIZE` 需留出余量。单实例启用 KV 池时同理：8 卡 TP8 即 8 × `dram.size`。

2. **设备节点按服务划分**
   `hosts/<host>/host.yaml` 仅包含列表型硬件差异（`/dev/davinci*` 等）。prefill 与 decode 分别映射各自的卡，二者均保留 `davinci_manager`、`devmm_svm`、`hisi_hdc`；单实例模式使用同一文件中的 `single:` 映射全部 8 卡。
   映射子集时，`P_NPUS` / `D_NPUS` / `S_NPUS` 必须填写**容器内逻辑编号**（通常为 `0,1,2,3` 或 `0..7`），物理卡由 `devices:` 决定。填写物理编号会导致 `ASCEND_RT_VISIBLE_DEVICES ... invalid / aclInit 107001`。

3. **单机使用 `network_mode: host`**
   容器直接使用宿主网络，端口不能重复；监听地址由 `BIND_IP` 决定。

4. **router 与 KV 连接器**
   `KV_CONNECTOR` / `KV_BOOTSTRAP_PORT` 等键保留给 `vllm-router`（`router/Dockerfile`，当前未启用），当前默认的 PD 拓扑（`shim/gateway/topologies/pd.py`）不使用它们，而是直接使用 prefill 响应中的 `kv_transfer_params`。single 模式固定使用一跳 `SingleTopology`，忽略 `ROUTER_IMPL` 与 KV 连接器相关 PD 键。保留的 vllm-router 路径中，使用 `--kv-connector mooncake` 时 `--prefill <url> <port>` 的第二个参数为 bootstrap 端口；部分传输后端（例如 memfabric）握手语义不同，可设为 `none`。`check.py` 仍会校验 `kv-p.json` 的 Mooncake `kv_port` 与 `KV_BOOTSTRAP_PORT`（非空且非 `none` 时）一致。

5. **不要提交真实配置**
   `hosts/*`、`versions.env`、`*.secret.env` 已在 `.gitignore` 中。`git add -f` 会绕过忽略规则，应避免误用。

6. **单实例的 Engram/PLE 占用宿主内存**
   Qwen3.8-Flash-Next 的 51B n-gram 表在该 w4a8 checkpoint 中为 BF16，约 95.4 GiB，通过 `--engram-config '{"cpu_offload":true}'` 放在宿主内存。机器至少需预留 95.4 GiB 加运行余量（建议 128 GB 以上）。`/dev/shm` 与宿主内存是独立的资源，不应相互挤占。单实例启动后 CPU 内存明显上涨属于正常现象。

7. **static kernel 编译缓存必须挂载**
   `torch_npu` 将 static kernel 的 dump/编译产物与 `static_kernel_cache` 放在 `<cwd>/static_kernel_compile_outputs`。容器默认 cwd 为 `/workspace`，未挂载时每次 `down/up` 都会重新编译。`compose.yaml` 固定 `working_dir: /workspace`，并将 `${STATIC_KERNEL_CACHE_DIR:-/data/cache/static-kernel}` 挂载到该路径（默认值不随 `CACHE_ROOT` 变化；`CACHE_ROOT` 非 `/data/cache` 时需显式设置 `STATIC_KERNEL_CACHE_DIR`，且 `check.py` 的编译缓存清理按 `${CACHE_ROOT}/static-kernel` 查找，二者保持一致）；在相同 CANN、设备与算子图下，重启会直接复用缓存 run 包。更换镜像/CANN 版本或算子图变化导致 cache key 变化时会自动 miss；需要强制重编时清空该目录。
   Super kernel 不单独落盘，它与 static kernel 属于同一次 `op_compiler` 调用（`--enable_super_kernel`），产物位于同一 `result_root`，配置也参与 cache key。因此同一挂载同时覆盖两者。只写 `enable_static_kernel=true` 而不写 `enable_super_kernel` 时，vllm-ascend 默认也会打开 super kernel；需显式写 `false` 才能保持关闭。

8. **`/dev/shm` 必须为 P/D 共享卷，不能使用 `shm_size` 隔离**
   MemCache 的 `host_shm` 协议让 decode 的 rank 直接 mmap prefill rank0 创建的 `/dev/shm/memfabric_hybrid_0`；按容器隔离会报 `Imported shm file not ready ... /dev/shm/memfabric_hybrid_0`。此外，PreemptOffload 每个 rank 会创建 `cpu_bytes_to_use_per_rank` 大小的文件，进程退出时不会 unlink，多次重启可能写满卷。因此 `make down` 使用 `docker compose down --volumes` 连带删除该 tmpfs 卷；配置变更应执行完整的 down/up，避免长期只重启单个引擎。

9. **其他热启动缓存**
   `${CACHE_ROOT}` 已挂载到 `/root/.cache`，vLLM 的 graph compile cache（`vllm/torch_compile_cache`）、`torch_extensions`、HuggingFace 等均在此复用。`engine/common.sh` 还将两个默认位于挂载点之外的缓存重定向到该目录：
   - `TRITON_CACHE_DIR`：默认 `~/.triton/cache`（Qwen4 线性注意力等自定义 kernel 会写入），改为 `/root/.cache/triton`。
   - `TIKTOKEN_CACHE_DIR`：默认 `/tmp/data-gym-cache`（tokenizer BPE），改为 `/root/.cache/tiktoken`。

   `/workspace/runtime` 与 `/workspace/static_kernel_install` 属于运行期状态或已安装 kernel，不是可复用缓存，不应挂载。`VLLM_RPC_BASE_PATH`、`vllm_dist_*` 等进程间 IPC 也不应持久化。

10. **MemCache host_shm 大页（`/dev/hugepages`；1.2 当前启用）**
    - **预留计算**：按 `hosts/<host>/mmc-local.conf` 的 `world_size × dram.size` 再留 8 GiB 余量。1.2 为 `world_size=8 × 80GiB = 640GiB`，加余量共 648GiB，即 331776 个 2MiB 页。1.2 GRUB 参数为 `default_hugepagesz=2M hugepagesz=2M hugepages=331776`；重启前宿主 `HugePages_Total=0` 或未达预期时 `make check` 会失败（`HUGEPAGES_REQUIRED=true`）。
    - **挂载与权限**：引擎（`prefill`/`decode`/`single`，通过 `x-engine`）挂载宿主 `/dev/hugepages:/dev/hugepages:rw`；`kv-meta`/`kv-master`/`router` 不挂载。持久权限用宿主 `/etc/systemd/system/dev-hugepages.mount.d/10-vllm-permissions.conf`（`[Mount] Options=uid=1500,gid=<HwHiAiUser gid>,mode=0770,pagesize=2M`）；`engine/root_init.sh` 在降权前对 `/dev/hugepages` 再做一次幂等 `chown/chmod` 兜底。
    - **过渡兼容**：`hosts/<host>/.env` 的 `HUGEPAGES_REQUIRED=true` 开启严格校验；缺省/`false` 时 `check.py` 只打印 WARN，未预留大页（如尚未迁移的主机）时 `HugePages_Free=0`，MemFabric 回退 `/dev/shm`。1.2 已开启严格校验。
    - **残留清理**：`/dev/hugepages` 不是 Docker volume，`down --volumes` 不会清它；hugetlbfs 文件删除后大页才归还 `HugePages_Free`。`make down` 停容器后调用 `scripts/cleanup-hugepages.sh`（一次性 `VLLM_IMAGE` root 容器删除 `/dev/hugepages/memfabric_hybrid_*`）；`make up` 启动前也会调用该脚本处理上次异常残留，但检测到仍有运行中容器挂载 `/dev/hugepages` 时自动跳过。**`up-service`/`restart-service` 单服务重启不调用清理**，避免误删另一运行中实例的大页文件；需要手动清理时可执行 `make clean-hugepages HOST=<host>`（同样有运行中容器保护）。
    - **验证与回滚**：重启后检查 `/proc/cmdline`、`/proc/meminfo`（`HugePages_Total/Free`、`Hugepagesize=2048kB`、`Hugetlb`）、各 NUMA 节点 `hugepages-2048kB/{nr_hugepages,free_hugepages}`、`findmnt /dev/hugepages` 及权限、`/dev/hugepages/memfabric_hybrid_*` 残留；启动后应看到 `memfabric_hybrid_0..7` 各 80GiB、`HugePages_Free` 仅剩余量、容器 `/dev/shm` 不再出现 8×80GiB 文件。回滚：先 `make down HOST=<host>` 清残，恢复 `/etc/default/grub` 原备份并 `sudo update-grub` 后重启（或停栈后把各 NUMA 节点 `nr_hugepages` 写 0 临时释放），删除 systemd mount drop-in，并将 `HUGEPAGES_REQUIRED` 置回 `false`。

## 本地测试与校验

测试按模块领域拆在 `tests/<module>/{unit,integration}/`，公共 fixture/构造器在 `tests/conftest.py` 与 `tests/helpers/`；无真实 NPU、Docker 或外部网络依赖，也不使用真实 sleep 等待。测试树与各模块的依赖注入边界见 [架构与仓库结构](architecture.md)。

```bash
# 安装测试依赖（纯 CPU：pytest / fastapi / httpx / uvicorn / PyYAML）
python -m pip install -r requirements-test.txt

# 纯 CPU 全量测试（也可用已有虚拟环境：/path/to/venv/bin/python -m pytest -q tests）
make test                    # 等价于 python -m pytest -q tests

# 静态检查（与 CI 一致）
python -m compileall -q shim scripts engine tests
bash -n engine/*.sh scripts/*.sh scripts/quality/*.sh tests/shell/*.sh
bash tests/shell/test_pin_git_source.sh
python -c "import yaml; yaml.safe_load(open('compose.yaml')); yaml.safe_load(open('hosts/host.yaml.example'))"
```

`.github/workflows/ci.yml` 在 push 到 `main` 与 pull request 时执行同样的测试与静态检查；依赖清单为 `requirements-test.txt`。

- gateway 单测通过注入 `GatewayConfig`、`httpx.MockTransport`、fake topology/clock 覆盖配置解析、SSE/capture、spool 边界、路由/透传/错误路径；
- `scripts/check.py` 集成测试在临时仓库 + `FakeHost` 上运行，不触碰真实 `/proc`、docker、git 远程或宿主机权限；
- `engine` 测试用隔离环境执行 `DRY_RUN=1` 参数打印与本地 git `file://` 仓库，`tests/shell/test_pin_git_source.sh` 同时被 pytest 包装执行。

## 推送前检查

```bash
# 1. 确认没有主机配置被跟踪
git ls-files | grep -E '^hosts/[^/]+/' && echo "存在被跟踪的主机配置"

# 2. 扫描可能的敏感信息（按需补充关键字）
git grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}|/home/|/data/|secret|password' -- . ':!README.md' ':!docs/'

# 3. 确认 versions.env 未被跟踪
git ls-files | grep -x versions.env && echo "versions.env 被跟踪"
```

若敏感信息已进入历史提交，仅删除文件不足以清除，需要改写历史后再推送。
