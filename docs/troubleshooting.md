# 故障排查

本文档汇总常见故障与排查方向。部署与命令见 [运行与维护](operations.md)，配置见 [配置参考](configuration.md)，日志与监控见 [日志与监控](logging.md)。

| 现象 | 排查方向 |
|---|---|
| `make check` 报端口重复 | PD 模式检查 `P_PORT` / `D_PORT` / `ROUTER_PORT` / `METRICS_PORT`；单实例检查 `S_PORT` / `ROUTER_PORT` / `METRICS_PORT`（`S_PORT` 必须为内部端口且不等于 `ROUTER_PORT`；`METRICS_PORT` 当前仅做冲突检查，无监听） |
| 容器启动但 `/health` 一直不通 | 执行 `make logs`；检查模型路径、显存利用率与 capture 配置 |
| router 未就绪/一直 503 | router 独立轮询后端 `/v1/models`；检查 `docker logs` 中 `backends not ready`、引擎健康与 `make ps`；单实例确认 `S_PORT` 与 router 环境一致 |
| 单实例客户端连 8080 失败或行为不符 | 单实例对外入口是 `ROUTER_PORT`（默认 8080），`S_PORT`（默认 8300）只是引擎内部端口；确认已启动 `router` 服务（`make ps`） |
| `curl router:8080/health` 返回 503 | `/health` 与 `/healthcheck` 响应一致：后端未就绪返回 503，查看 `backends` 字段与 router/引擎日志；就绪为 200 |
| 容器启动报 `NetCommGetSelfHome` / HCCL `ra init failed,return[19] ...` / `hcclGetRootInfo ... error code is 19` | `ENGINE_UID` 在容器内缺少 passwd/group 条目：确认使用当前 `engine/root_init.sh`，且 `ENGINE_UID` 未被其他账号占用、`ENGINE_GID` 为宿主机 `HwHiAiUser` gid |
| 报 `Failed to open file:/etc/hccn.conf` / AdxlEngine `status: 503900` | 宿主机 `/etc/hccn.conf` 缺失或权限不可读；compose 会只读挂到 `/etc/hccn.conf.host`，由 `root_init.sh` 复制为容器内 0644 `/etc/hccn.conf`，确认挂载与 `root_init.sh` 正常执行 |
| 模型加载报 `FileNotFoundError` / `Permission denied` | 引擎以 `vllm` 账号运行；`make check` 会补 `hosts/<host>/`、`env/`、`engine/`、`shim/` 与模型目录读权限并拒绝符号链接逃逸，按 check 提示修复 |
| 修改 `PD_MAX_INFLIGHT` / `PD_RESET_TOKEN` / `PD_REPETITION_*` 等后不生效 | 确认修改的是 `hosts/<host>/.env` 且已重建 router（`make router HOST=<host>` 或 `make up-service HOST=<host> SERVICE=router`；`make restart-service` 不会重新读取配置）；这些参数均由 `router.environment` 透传，检查变量名拼写与 [配置参考](configuration.md)「Router / Gateway 运行参数」 |
| 单实例启动后内存大幅上涨 | Engram/PLE 处于 CPU offload，该 w4a8 checkpoint 的 BF16 表约 95.4 GiB，宿主内存至少 128 GB；使用 `free -h` 确认未触发 OOM |
| 单实例报 `SPEC_METHOD=dflash 需要 DRAFT` | 使用模型自带 MTP 时改为 `SPEC_METHOD=qwen3_5_mtp`，并将 `DRAFT` 置空 |
| 单实例 KV 池未生效 | 确认 `S_KV_TRANSFER_CONFIG` 非空、`kv-meta` 健康、`mmc-local.conf` 的 `world_size` ≥ TP |
| decode 的池命中率始终为 0 | 确认 `mmc-shm` 同时挂载到 P/D，且 `kv-meta` 只有一份 |
| `docker compose config` 报项目名非法 | 主机名包含点号时使用 Makefile 封装，不要手动指定 `-p` |
| 长 prompt 并发上不去 | 检查 decode 的 `vllm:kv_cache_usage_perc` 与 `request_queue_time_seconds` |
| 启动正常，首条长请求报 `aclnnQsaUnionInputs ... not in libopapi.so` | A2 镜像缺少 Union GBSA 算子：在 additional-config 中设置 `"enable_qsa_union_prefill": false`，并使用包含对应修复的 vllm-ascend 分支 |
| 引擎日志反复出现 `Trying to connect to 127.0.0.1:6000 ... errno:111` / `[RECOVER] attempt N/5` | KV 池的 MemCache config store 未运行：通常是 `down` 后仅用 `up-service --no-deps` 重建引擎，`kv-meta` 未恢复。使用 `make up HOST=...` 拉起完整栈 |
| 首次请求 TTFT 为 1–2 分钟，之后恢复正常 | 引擎的 JIT 与建图尚未预热，先执行 `make perf HOST=... ARGS=warmup` |
| 引擎日志报 `Failed to access hugepage dir /dev/hugepages` / 回退 `/dev/shm`，或 `/proc/meminfo` 中 `HugePages_Total=0` / `HugePages_Free is 0` | 宿主机未预留/未挂载 2M hugetlbfs：检查 `/proc/cmdline` 的 `default_hugepagesz=2M hugepagesz=2M hugepages=<N>`、`findmnt /dev/hugepages`、`HugePages_Total/Free` 与 NUMA 节点；1.2 需 `hosts/1.2/.env` 设 `HUGEPAGES_REQUIRED=true` 并重启；1.8 过渡期保持 false/缺省会回退 `/dev/shm` |
| `make check` 报 `/dev/hugepages/memfabric_hybrid_*` 残留，或 down 后 `HugePages_Free` 未恢复 | `/dev/hugepages` 不是 Docker volume：先确认无运行中容器挂载 `/dev/hugepages`，执行 `make clean-hugepages HOST=...`（或完整 `make down`/`make up`，up 前会自动清理）；若仍不释放检查是否有其他进程占用或需重启节点 |
| 本地 `pytest` 测试受宿主机部署环境影响 | `tests/conftest.py` 会自动清理 `PD_*`/`LB_*`/`QWEN36_*`/`ROUTER_*`/`VLLM_*`、`STACK_MODE` 等变量；新增测试应通过 `GatewayConfig` 或 `load_settings(env=...)` 显式注入配置，不要依赖宿主环境 |
| `scripts/check.py` 报错但需要离线复现/调试 | 规则实现位于 `scripts/deploycheck/rules.py`，宿主探测集中在 `host.py`；可在临时仓库中注入 `Host` 子类运行，纯规则不读写真实 `/proc`/权限；单测入口 `tests/scripts/integration/test_check_cli.py` |
| 修改 `engine/prefill.sh` / `decode.sh` / `single.sh` 后想快速验证参数 | 执行 `DRY_RUN=1`（`make args`）预览，或直接运行 `tests/engine/integration/test_engine_args.py`；纯函数库在 `engine/lib.sh`，可在无 HOST_ID/MODEL 的环境单独 source |
| 切换 vllm-ascend 分支后出现 `too many values to unpack` 等图缓存错误 | `check.py` 会按 `${CACHE_ROOT}/.vllm-ascend-compile-sha` 自动清编译缓存；若绕过 check 重启，确认容器内 `engine/common.sh` 探针已执行，必要时手动清理 `triton`/`vllm`/`torch_extensions`/`static-kernel` 与 `/workspace/static_kernel_compile_outputs` |
| `PD_MONITOR_SPOOL_TTL=24h` 等配置启动失败（旧版本） | 当前 `load_settings()` 支持 `s/m/h/d` 时长后缀与纯秒数；确认使用的是重构后的 `shim/gateway/config.py` |
