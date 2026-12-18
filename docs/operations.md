# 运行与维护

本文档描述部署前置条件、常用命令、启动/关闭语义、关键运行约束与推送前检查。部署流程请参阅 [README](../README.md)。

## 前置条件

- 单机 Ascend 910B（8 卡），CANN 与 driver 已正确安装，`npu-smi info` 输出正常。
- 宿主机存在 `HwHiAiUser` 组与 `/etc/hccn.conf`，部署用户属于 `HwHiAiUser` 组；`make init` / `check.py` 会创建并校验专用 `vllm` 服务账号（`ENGINE_UID`，默认 1500）与设备/缓存权限，详见 [README](../README.md)「缓存属主与编译缓存探针」。
- Docker Engine 与 Compose v2.20+（需要 `start_interval` 与 `depends_on: service_healthy`）。
- vLLM Ascend 镜像，版本记录在 `versions.env`。
- 模型权重；使用投机解码时还需对应的 draft 模型。

## 常用命令

| 命令 | 作用 |
|---|---|
| `make init HOST=node1 [MODE=single]` | 从 `*.example` 生成 `hosts/<host>/` 与 `versions.env` |
| `make check HOST=node1` | 校验路径、端口、JSON、TP/world_size 一致性与 `compose config`（按 `STACK_MODE`） |
| `make args HOST=node1 [SERVICE=decode]` | 以 `DRY_RUN=1` 打印最终参数；单实例模式默认打印 `single` |
| `make up HOST=node1` | 执行 `check` 后按 `STACK_MODE` 启动对应 profile，并等待健康检查 |
| `make down HOST=node1` | 停止并移除容器，删除 `mmc-shm` 卷并清理 `/dev/hugepages` 残留 |
| `make logs HOST=node1` | 跟踪日志 |
| `make ps HOST=node1` | 查看状态 |
| `make up-service HOST=node1 SERVICE=router` | 仅重建单个服务，不处理依赖服务 |
| `make restart-service HOST=node1 SERVICE=router` | 仅重启单个服务，不重新读取配置 |
| `make router HOST=node1` | 重建 router 服务 |
| `make perf HOST=node1 ARGS="warmup\|bench\|sweep\|profile\|collect\|logstats ..."` | 性能诊断：预热、指标采集、trace、现场取证（直连引擎内部端口） |
| `make install-unit` | 渲染并安装 systemd 单元（需要 sudo） |

`HOST` 可以包含点号（例如 `1.2`），Makefile 会自动将项目名转换为合法形式（`vllm-1-2`）。

## 启动与关闭语义

- 引擎服务（prefill / decode / single）使用 `restart: "no"`，崩溃后停止，不会无限重启；需要开机自启时使用 `systemd/vllm-stack@.service`。
- 基础设施与 router 使用 `restart: unless-stopped`，可在秒级启动并独立重启。router/gateway 在 PD 与 single 模式都运行；`kv-meta` 的 profile 为 `["pd", "single"]` 且 `single` 显式 `depends_on` 它，因此单实例模式总是启动 `kv-meta`（即使不配置 KV 池）。
- 引擎服务启用 compose `init: true`：Docker 注入的 init（tini）作为容器 `PID 1` 回收孤儿进程并转发信号；入口链最终 `exec python3 log_dedupe.py -- vllm serve ...`，由 `log_dedupe.py` 作为轻量 supervisor 合并/去重日志、转发 SIGTERM/SIGINT/SIGHUP 给 vLLM 子进程并传递退出码（`docker stop` 信号经 tini → `log_dedupe.py` → vLLM 转发）。去重前的原始日志落盘到 `${CACHE_ROOT}/vllm-logs/`。
- `env/common.env` 为引擎设置 `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=60`：仅给 EngineCore/Worker 收到 SIGTERM 后的清理宽限，不改变默认 `--shutdown-timeout=0`（立即 abort 在途请求）的语义。引擎 `stop_grace_period` 默认 240 秒（`${STOP_GRACE:-240s}`），必须大于内部清理宽限；`router`、`kv-meta`、`kv-master` 为 30 秒。
- 使用 `systemd/vllm-stack@.service` 时，单元内 `TimeoutStopSec=300` 需不小于 `STOP_GRACE` + 余量；修改单元文件后需重新执行 `make install-unit` 并 `systemctl daemon-reload`。
- 健康检查：
  - `prefill` / `decode`：`curl 127.0.0.1:<port>/health`
  - `single`：`curl 127.0.0.1:${S_PORT}/health`（引擎内部端口，模板默认 8300；compose 未设时回退 8300）
  - `router`：`curl http://${BIND_IP}:${ROUTER_PORT}/health` 或 `/healthcheck`（两者同一响应，就绪 200，否则 503）；响应包含 `status`、`mode`、`backends`、`active_requests`、`total_requests`。也可用 `/v1/models` 探活
  - `start_interval` 默认 10s（`HEALTH_START_INTERVAL`）、`interval` 默认 15s（`HEALTH_INTERVAL`）：端口就绪后转为健康；`start_period` 默认 30m，仅作为告警上限。
  - `single` 通过 `depends_on: condition: service_healthy` 等待 `kv-meta`；`router` 启动后自行轮询后端 `/v1/models` 判断就绪，不再硬依赖具体引擎服务；`make up --wait` 同时等待引擎与 router 健康。
  - 监控接口：`GET http://${BIND_IP}:${ROUTER_PORT}/monitor/active`、`/monitor/requests`、`/monitor/events`、`/monitor/backends`、`/monitor/vllm/{role}/metrics`；设置 `PD_MONITOR_TOKEN` 后需 `Authorization: Bearer <token>`。详见 [日志与监控](logging.md)。

## 关键约束

1. **KV 池依赖共享的 `/dev/shm`**
   `compose.yaml` 声明 tmpfs 卷 `mmc-shm`，同时挂载到 prefill 与 decode 的 `/dev/shm`。若 P/D 使用独立的 `/dev/shm`，decode 无法命中 prefill 写入池中的 segment。池大小等于 rank 数 × `mmc-local.conf` 中的 `dram.size`，`MMC_SHM_SIZE` 需留出余量。单实例启用 KV 池时同理：8 卡 TP8 即 8 × `dram.size`。

2. **设备节点按服务划分**
   `hosts/<host>/host.yaml` 仅包含列表型硬件差异（`/dev/davinci*` 等）。prefill 与 decode 分别映射各自的卡，二者均保留 `davinci_manager`、`devmm_svm`、`hisi_hdc`；单实例模式使用同一文件中的 `single:` 映射全部 8 卡。
   映射子集时，`P_NPUS` / `D_NPUS` / `S_NPUS` 必须填写**容器内逻辑编号**（通常为 `0,1,2,3` 或 `0..7`），物理卡由 `devices:` 决定。填写物理编号会导致 `ASCEND_RT_VISIBLE_DEVICES ... invalid / aclInit 107001`。

3. **单机使用 `network_mode: host`**
   容器直接使用宿主网络，端口不能重复；监听地址由 `BIND_IP` 决定。

4. **router 与 KV 连接器**
   `KV_CONNECTOR` / `KV_BOOTSTRAP_PORT` 等键保留给 `vllm-router`，当前默认的 PD 拓扑（`shim/gateway/topologies/pd.py`）不使用它们，而是直接使用 prefill 响应中的 `kv_transfer_params`。single 模式固定使用一跳 `SingleTopology`，忽略 `ROUTER_IMPL` 与 KV 连接器相关 PD 键。保留的 vllm-router 路径中，使用 `--kv-connector mooncake` 时 `--prefill <url> <port>` 的第二个参数为 bootstrap 端口；部分传输后端（例如 memfabric）握手语义不同，可设为 `none`。`check.py` 仍会校验 `kv-p.json` 的 Mooncake `kv_port` 与 `KV_BOOTSTRAP_PORT`（非空且非 `none` 时）一致。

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

测试按模块领域拆在 `tests/<module>/{unit,integration}/`，公共 fixture/构造器在 `tests/conftest.py` 与 `tests/helpers/`；无真实 NPU、Docker 或外部网络依赖，也不使用真实 sleep 等待：

```bash
# 安装测试依赖（纯 CPU：pytest / fastapi / httpx / uvicorn / PyYAML）
python -m pip install -r requirements-test.txt

# 纯 CPU 全量测试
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
git grep -nE '([0-9]{1,3}\.){3}[0-9]{1,3}|/home/|/data/|secret|password' -- . ':!README.md'

# 3. 确认 versions.env 未被跟踪
git ls-files | grep -x versions.env && echo "versions.env 被跟踪"
```

若敏感信息已进入历史提交，仅删除文件不足以清除，需要改写历史后再推送。
