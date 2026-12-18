# AGENTS.md

本仓库是面向单机 Ascend 910B 的 vLLM 部署骨架，通过 Docker Compose 管理 `pd`（Prefill/Decode 分离）与 `single`（单实例）两种模式，对外统一由 `router`（gateway）容器暴露 OpenAI 兼容接口。AI 代理在此仓库进行部署、运维、排障或改动时，先按本文约束工作，细节以 `docs/` 为准。

## 先读什么

1. [`docs/README.md`](docs/README.md)：文档索引。
2. 按任务选读：
   - 架构与接口契约：[`docs/architecture.md`](docs/architecture.md)
   - 配置体系与参数映射：[`docs/configuration.md`](docs/configuration.md)
   - 启动/停止、权限、缓存、大页：[`docs/operations.md`](docs/operations.md)
   - 日志、监控与指标：[`docs/logging.md`](docs/logging.md)
   - 性能诊断：[`docs/performance.md`](docs/performance.md)
   - 单实例模式差异：[`docs/single-instance.md`](docs/single-instance.md)
   - 故障排查：[`docs/troubleshooting.md`](docs/troubleshooting.md)
   - 已知限制与设计取舍：[`docs/design.md`](docs/design.md)

## 硬性约束

- **真实配置不入 Git**：`hosts/<host>/`、`versions.env`、`*.secret.env` 已被忽略；仓库只提交 `*.example` 模板。不要用 `git add -f` 绕过忽略规则，也不要把地址、路径、密钥写进受跟踪文件。
- **走仓库入口，别绕过保障**：优先使用 Makefile 目标（`make init/check/args/up/down/ps/logs/perf/test`），不要手动拼装 `docker compose` 命令。`make check` 与启动脚本自带配置校验、权限修复、编译缓存戳、大页清理等保障；绕过它们会跳过这些行为。
- **配置改动后核对最终生效值**：环境变量按 `env/common.env` → `hosts/<host>/runtime.env` → `hosts/<host>/.env` 顺序覆盖，后者生效。不要只凭修改的文件判断结果，用 `make args`、`make check`、`docker compose config` 或运行中进程的 cmdline 确认。无法识别的 `COMMON_*`/`P_*`/`D_*`/`S_*` 变量会被当作 CLI 参数传给 vLLM 并导致启动失败。
- **行为变更同步文档**：改动接口、配置项、启动语义或运维流程时，同步更新对应 `docs/` 与模板。

## 启动、停止与变更

- 配置变更（尤其是 `.env`、`runtime.env`、KV/additional-config、镜像）使用完整重建：先 `make down HOST=<host>`，再单独执行 `make up HOST=<host>`，两条命令分开执行。
- `make down` 会删除 `mmc-shm` 卷并清理 `/dev/hugepages` 残留；`make up` 启动前会再次清理残留、执行完整 `make check` 并等待健康检查（默认 `UP_TIMEOUT=1800`）。
- `make up-service` / `make restart-service` **不会重新读取配置**，也不会清理大页残留；仅用于明确需要单服务重建/重启的场景（例如重建 `router` 读取新环境变量）。
- 引擎服务 `restart: "no"`，崩溃后不会自动拉起；基础设施与 `router` 使用 `restart: unless-stopped`。单实例模式总是启动 `kv-meta`。
- 变更或重启前确认没有正在运行的压测或业务请求；不要并发执行会争抢 NPU、共享内存或同一端口/卷的操作。
- 修改主机配置前先在原位置备份；不要留下让服务无法回滚的中间状态。
- 编译缓存失效由仓库自身的缓存戳机制负责（`scripts/deploycheck/compile_cache.py` 与 `engine/common.sh` 按镜像和源码分支生成戳并清理缓存），不要绕过 `make check`/`make up` 或在 AGENTS 流程里手工清缓存。若发现新的缓存污染场景未被覆盖，应改仓库逻辑而非依赖手工步骤。

## 验证与测量

- 健康检查通过不等于引擎完成预热。首次请求可能触发 JIT 编译与建图，长 prompt 的 TTFT 可达 1–2 分钟；性能测量前先 warmup（`make perf HOST=<host> ARGS=warmup`，或使用 `bench`/`sweep`/`profile` 的默认 warmup）。
- 检查实际生效项：`make ps HOST=<host>`、容器健康状态、启动参数与日志中的实际 commit/版本、`/health`（或 `/healthcheck`）与 `/v1/models`。
- 性能测量必须记录完整条件：模式、镜像与源码版本、关键配置、并发、输入/输出长度、是否 warmup。单变量变更，同一次启动内重复测量，避免把重启方差当成收益。
- 注意测量路径：`make perf` 直连引擎内部端口；PD 模式下它直连 `decode` 而绕过 `router`。需要测网关/完整链路时使用连接到 `ROUTER_PORT` 的基准脚本，并确认请求使用的 prompt 不会因共享前缀缓存而失真。
- profiler 只用于定位热点，采样期间的时序/吞吐会被扭曲，不能作为性能结论。
- 正确性对比先固定输入与采样条件，确认两次运行使用的是同一批 prompt；不要把 `temperature=0` 当作严格逐 token 确定性。
- 开启 token/prompt capture 会记录完整会话内容，仅在确需取证且明确授权后临时开启，用完关闭并注意磁盘与隐私边界。

## 排障方法

- 先读 [`docs/troubleshooting.md`](docs/troubleshooting.md)，再按层次定位：`router`/gateway → 引擎进程 → KV/连接器或元数据服务 → 编译缓存/图 → 权限、共享内存、大页 → 镜像/版本。
- 先收集证据再决定是否重启：`make ps`、`make logs`、`make check`、`/monitor/*`、`/metrics`、`make perf ... ARGS=collect` 及关键日志扫描。区分显式失败（4xx/5xx、进程退出、OOM）与静默输出异常，两者的排查路径不同。
- 不要用盲目重启或扩大压力来“试试看”；先确定观测指标与触发条件。

## 提交前检查

```bash
make test
python -m compileall -q shim scripts engine tests
bash -n engine/*.sh scripts/*.sh scripts/quality/*.sh tests/shell/*.sh
bash tests/shell/test_pin_git_source.sh
python -c "import yaml; yaml.safe_load(open('compose.yaml')); yaml.safe_load(open('hosts/host.yaml.example'))"
```

并确认没有主机配置或敏感信息进入暂存区/历史。
