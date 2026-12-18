# 日志与监控

本文档记录部署栈的日志分层、请求生命周期字段、监控 HTTP/SSE 接口、指标与本地事件缓存。架构说明见 [架构与仓库结构](architecture.md)。

## 日志分层

### 1. 引擎日志（`log_dedupe.py`）

`prefill` / `decode` / `single` 容器最终都通过 `engine/log_dedupe.py` 启动 `vllm serve`：

- stdout/stderr 按行合并转发；转发 SIGTERM/SIGINT/SIGHUP，并传递子进程退出码；
- 对**所有**输出行（不只带 `(Worker_TP...)` 前缀的行——vllm-ascend logger、C++ 组件日志、tqdm 进度条没有 worker 前缀）做归一化去重：去掉进程前缀/时间戳/pid-tid，把 rank/TP/EP/NPU 编号、耗时/显存/端口等数字折叠成 `N` 得到归一化 key（压缩为 16 字节摘要）；首次出现输出，重复行抑制。key 保存在 65536 条有界 LRU（`MAX_SEEN`，内存恒定），不会在见到第 rank 次时删除 key（否则反复打印的行会在下一轮重新漏出，且无前缀日志没有 rank 标识）；
- `ERROR` / `CRITICAL` / Traceback / `*Error*` / `*Exception*`、访问/请求日志与吞吐统计始终原样输出；
- tqdm 进度条从 stdout 过滤（raw 保留）；
- 去重前的全量原始行写入 `${CACHE_ROOT}/vllm-logs/raw-<role>-<pid>.log`（容器内 `/root/.cache/vllm-logs`，宿主可见、容器重建后仍在），单文件超过 100MB 轮转一份 `.1`；`LOG_DEDUPE_RAW_DIR` 可改目录，置空关闭落盘；只有 stdout 受去重影响。
- stdout 还会过滤第三方 Python `FutureWarning` 与其源码行，以及部署侧 `VLLM_*` 配置变量触发的 `Unknown vLLM environment variable detected` 警告（raw 日志保留全量）。`env/common.env` 仍保留 `PYTHONWARNINGS=ignore::FutureWarning`，但 torch_npu 导入时会在 `warnings.filters` 头部插入 `once/FutureWarning` 把环境变量过滤器盖掉，因此实际由 `log_dedupe.py` 在 stdout 兜底。
- 过滤/去重规则在 `DedupeProcessor` 纯状态机中实现，`RawLog` 的目录/tag/pid/轮转阈值可注入；`main` 只负责子进程与信号转发，便于离线单测。

查看：`docker logs` / `make logs HOST=<host>`。需要完整未去重内容时看 `${CACHE_ROOT}/vllm-logs/`。

### 2. Gateway 日志（`router`）

`shim/gateway/app.py` 的 `setup_logging` 把所有日志双写（日志路径来自 `GatewayConfig.lb_proxy_log_file`，即 `LB_PROXY_LOG_FILE` 启动时读取一次）：

- stdout → `docker logs`（`make logs` 可见）；
- 文件 `/tmp/pd_proxy.log`（可用环境变量 `LB_PROXY_LOG_FILE` 覆盖；文件名沿用历史名称）。

格式：

```text
YYYY-MM-DD HH:MM:SS,mmm LEVEL [logger.name] message
```

主要 logger：

- `gateway`：请求生命周期、拒绝与错误；
- `gateway.backends`：后端就绪轮询；
- `gateway.topology.pd` / `gateway.topology.single`：拓扑编排；
- `gateway.monitor`：请求 registry / 事件分发；
- `gateway.spool`：本地 SQLite spool 与批量导出；
- `gateway.sse` / `gateway.capture` / `gateway.metrics`：辅助模块。

关闭 uvicorn access log，`/health`、`/healthcheck`、`/metrics`、`/monitor/*` 轮询不产生请求生命周期日志。

#### 启动与就绪日志

```text
gateway up; mode=pd|single active_requests=0
monitor spool enabled: /tmp/gateway-events/spool.db      # 仅在 PD_MONITOR_SPOOL_DIR 非空时
Prefill backend ready
Decode backend ready
Single backend ready
Prefill backend unavailable (N consecutive checks); rejecting new requests until it recovers
Gateway 启动日志 tail（仅 PD、后端未全部就绪时）：[Prefill]/[Decode] <行内容>
```

#### 请求生命周期日志

每个被接受的生成请求开始一条 INFO：

```text
req=<request_id> ip=<client_ip> api=<api> stream=<true|false> bytes=<body_bytes>
```

结束时一条 INFO：

```text
req=<request_id> ip=<client_ip> api=<api> done: stream=<true|false> status=<status> tokens=<n> retries=<n> reported_cached=<n> prefill=<seconds>s ttft=<seconds>s elapsed=<seconds>s
```

字段定义：

| 字段 | 含义 |
|---|---|
| `req` | gateway 内部生成的 UUID；同时作为响应头 `X-Request-Id` 返回，并转发给上游 |
| `ip` | `X-Forwarded-For` 第一段，否则客户端地址 |
| `api` | `/completions` 或 `/chat/completions` |
| `stream` | 请求 JSON 的 `stream` |
| `bytes` | 请求体字节数 |
| `status` | `200` 成功；`499` 客户端断开取消；`502` 上游连接/流失败；`500` 网关内部错误；上游在响应头提交前返回非 2xx 时记录上游真实状态码。请求体校验失败（400/413）与未就绪/限流拒绝（503/429）不创建请求上下文，不输出 `done` 行 |
| `tokens` | 完成 token 数；优先使用后端 `usage.completion_tokens`（见下方口径说明） |
| `retries` | PD recompute 重试次数（single 恒为 0） |
| `reported_cached` | 合并 P/D 后报告的 `usage.prompt_tokens_details.cached_tokens`（取已观测到的最大值） |
| `prefill` | PD 为 P 返回耗时；single 无 prefill 阶段记为 `0.00s` |
| `ttft` | 流式：请求开始到首个上游响应事件的时间；非流式为 `-1.00` |
| `elapsed` | 请求开始到结束的总耗时 |

**token 统计口径**：

- 非流式直接使用响应 `usage.completion_tokens`；
- 流式请求如果客户端未请求 `stream_options.include_usage`，gateway 会在发给后端的请求中内部注入 `include_usage=true`，在响应末尾消费 usage chunk 用于统计并**不转发该 chunk**（保持客户端可见响应面不变）；客户端原始请求了 `include_usage=true` 时正常透传；
- 收到 usage 后 `tokens`、`prompt_tokens`、`cached_tokens` 取后端真实值；如果没有收到 usage（旧版本/异常），回退为按带 `choices` 的响应块数累加；
- `cache_hit_ratio = cached_tokens / prompt_tokens`（`prompt_tokens > 0` 时），PD 使用 P/D 合并后的 cached tokens。

请求被拒绝时记录 WARNING（不产生 `done`）：

```text
<api> rejected: backends not ready (<backends>)
<api> rejected: inflight <n> >= limit <limit>
```

#### 错误日志与响应

- 上游在响应头提交前返回非 2xx：透传原始状态码与响应体，并记录对应 `done` 状态码；
- 连接失败：标准 502 JSON `{"error":{"message":...,"type":"upstream_error","code":"backend_unavailable"}}`；
- 流式中途失败：记录 `upstream stream error` 日志（traceback），若已进入 SSE 流则追加一个错误事件 `{"error":{"message":"Upstream stream failed: ...","type":"upstream_error","code":"stream_failed"}}` 并中断流；非流式返回 502 `stream_failed`；
- 常见拒绝/校验错误码：`backends_not_ready`(503)、`too_many_requests`(429)、`body_too_large`(413)、`invalid_json`(400)；
- PD 专属：`recompute_retry_exhausted`、`recompute_unsupported` 会作为流内错误事件或非流式响应体返回。

### 3. 调试 Capture（默认关闭）

打开 `PD_CAPTURE_TOKEN_IDS=1` 后，gateway 会让生成后端回传 `return_token_ids`，并在发送给客户端前剥离这些调试字段：

- 记录文件：`${PD_CAPTURE_DIR:-/tmp/pd_capture}/requests.jsonl`（容器内绑定到宿主 `${CACHE_ROOT}/pd-capture`，按 `PD_CAPTURE_MAX_BYTES` 轮转 `.1`~`.4`）；
- 命中异常时另写 `hits.jsonl`；
- 每条记录包含 `request_id`、`stream`、`prompt_chars`、`prompt_sha256`、`prompt_head/tail`、`prompt_token_ids`、采样参数、`completion_tokens`、`recompute_retries`、`reported_cached_tokens`、`elapsed_s`、`token_ids`、`text`、`reasoning`、`pieces`、`flags` 等；
- `PD_CAPTURE_STORE_PROMPT=1` 时额外保存完整 prompt；`PD_CAPTURE_MAX_TEXT`、`PD_CAPTURE_MAX_TOKENS`、`PD_CAPTURE_VOCAB_SIZE`、`PD_CAPTURE_MAX_BYTES` 可调上限。

### 4. 重复/结巴现场（默认开启）

`PD_REPETITION_WATCH=1`（默认）时，gateway 在请求结束时扫描生成文本尾部，发现明显重复时写：

- `${PD_REPETITION_DIR:-/tmp/pd_repetition}/events.jsonl`
- 日志 WARNING `repetition detected: spans=...` / `repetition record req=...`

`PD_REPETITION_STORE_PROMPT=1` 可记录 prompt 与输出片段；`PD_REPETITION_SCAN_CHARS` 控制扫描尾部长度。

## 请求 ID 语义

| 字段 | 含义 |
|---|---|
| `request_id` | gateway 生成的 UUID，全局唯一；用于 registry、事件、响应头 `X-Request-Id`、上游 `X-Request-Id`、日志与 capture |
| `client_request_id` | 客户端传入的 `X-Request-Id`（最多 200 字符），未传为 `null`；仅用于关联调用方 |

客户端重复传入相同 `X-Request-Id` 不会破坏 gateway 内部请求表。上游 vLLM 日志未必打印网关传入的 `X-Request-Id`，跨日志关联时以 gateway 的请求生命周期记录为主索引。

## 监控接口（`/monitor/*`）

在 `ROUTER_PORT` 下提供只读监控接口。默认开启；设置 `PD_MONITOR_TOKEN` 后所有 `/monitor/*` 要求 `Authorization: Bearer <token>`。`PD_MONITOR=0` 可整体关闭（返回 404）。监控接口不返回 prompt / 生成正文，只返回长度、token、耗时、状态等元数据。

### `GET /monitor/active`

返回当前活跃请求快照，按 `started_at` 升序：

```json
{
  "now": 1730000001.123,
  "instance_id": "node1",
  "mode": "pd",
  "count": 1,
  "by_api": {"/chat/completions": 1},
  "requests": [
    {
      "schema_version": 1,
      "instance_id": "node1",
      "mode": "pd",
      "state": "active",
      "request_id": "gateway uuid",
      "client_request_id": "client header or null",
      "api": "/chat/completions",
      "stream": true,
      "phase": "streaming",
      "status": "running",
      "error_code": null,
      "started_at": 1730000000.123,
      "elapsed_ms": 1000.0,
      "client_ip": "10.0.0.8",
      "request_bytes": 8192,
      "prompt_chars": 4096,
      "output_chars": 256,
      "chunks": 32,
      "first_response_ms": 800.0,
      "first_content_ms": 810.0,
      "ttft_ms": 800.0,
      "prefill_ms": 780.0,
      "prompt_tokens": 1024,
      "completion_tokens": 32,
      "cached_tokens": 512,
      "cache_hit_ratio": 0.5,
      "retries": 0
    }
  ]
}
```

- `phase`：PD 依次为 `prefill` → `decode` → `streaming` → `completed`；single 为 `waiting_first_token` → `streaming` → `completed`；
- `ttft_ms` 与历史日志/metrics 一致，定义为请求开始到首个上游响应事件的时间；
- `first_content_ms` 为请求开始到首个包含非空 content/reasoning/tool_call delta 的响应块；非流式为 `null`；
- 活跃阶段未收到最终 usage 前 token 字段可能是估算/为空，完成后以 usage 为准。

### `GET /monitor/requests/{request_id}`

返回指定请求的活跃快照或最近完成记录；不存在返回 404。

### `GET /monitor/requests?limit=100`

返回最近完成的请求记录（有界历史，默认保留最近 1024 条，由 `PD_MONITOR_HISTORY_SIZE` 控制）。响应体为 `{"mode": ..., "count": ..., "requests": [...]}`；结果按完成顺序升序返回最近 `limit` 条，`limit` 非正整数返回 400，超过历史长度时按历史长度截断。

完成记录主要字段：

```json
{
  "schema_version": 1,
  "event_id": "uuid",
  "event": "request.completed",
  "seq": 42,
  "instance_id": "node1",
  "mode": "pd",
  "state": "completed",
  "request_id": "gateway uuid",
  "client_request_id": null,
  "api": "/completions",
  "stream": true,
  "phase": "completed",
  "status": 200,
  "error_code": null,
  "started_at": 1730000000.123,
  "finished_at": 1730000003.456,
  "elapsed_ms": 3333.0,
  "first_response_ms": 800.0,
  "first_content_ms": 810.0,
  "ttft_ms": 800.0,
  "prefill_ms": 780.0,
  "decode_ms": 2553.0,
  "prompt_chars": 4096,
  "request_bytes": 8192,
  "output_chars": 1024,
  "chunks": 128,
  "prompt_tokens": 4096,
  "completion_tokens": 128,
  "cached_tokens": 2048,
  "cache_hit_ratio": 0.5,
  "retries": 0
}
```

### `GET /monitor/events`

SSE 事件流，推送 `request.started` 与 `request.completed`：

```text
id: 42
event: request.completed
data: {"schema_version":1,"event":"request.completed","seq":42,...}

```

- 每个事件包含全局递增 `seq`（为 SSE `id`）和 `event_id`（可作数据库幂等键）；
- 支持 `?since_seq=<n>`：连接时先从有界事件环补发 `seq > n` 的历史事件，再推送实时事件（事件环大小 `PD_MONITOR_EVENT_RING_SIZE`，默认 2048）；
- 每个订阅者有界队列（`PD_MONITOR_SUBSCRIBER_QUEUE_SIZE`，默认 256）；消费过慢时丢弃其最旧事件并计数，不阻塞请求路径；
- 空闲时每 15 秒发送 `: keepalive` 注释帧。

### `GET /monitor/stats`

返回 registry 与本地 spool 统计：`mode`、registry（`active`/`history`/`events`/`subscribers`/`subscriber_dropped`/`sink_dropped`）、`backends` 就绪状态；启用 spool 时还包含 `path`、`pending`、`acked`、`pending_bytes`、`dropped_total`、`write_errors_total`、`queue_depth`、`enqueue_dropped_total`。

### `GET /monitor/backends`

返回当前拓扑后端角色、地址、就绪状态和指标代理路径：

```json
{
  "mode": "pd",
  "backends": [
    {"role": "prefill", "host": "10.0.0.1", "port": 8100, "ready": true, "metrics_path": "/monitor/vllm/prefill/metrics"},
    {"role": "decode", "host": "10.0.0.1", "port": 8200, "ready": true, "metrics_path": "/monitor/vllm/decode/metrics"}
  ]
}
```

### `GET /monitor/vllm/{role}/metrics`

按需代理对应后端引擎的 `/metrics`（Prometheus 文本），角色为 `prefill` / `decode` / `single`。后端不可用或返回非 2xx 时 gateway 返回 502 JSON 错误。这样下游监控不需要知道各引擎内部端口即可采集 vLLM 自带指标（队列、KV cache、吞吐、投机接受率等）；`GET /metrics` 仍是 gateway 自身指标。

## Gateway 指标（`GET /metrics`）

`PD_METRICS=0` 或 `prometheus_client` 缺失时 `/metrics` 返回 404（内部指标门面降级为 no-op）：

原有指标（保持名称兼容）：

- `pd_proxy_requests_total{api,stream,status}`：请求计数；
- `pd_proxy_request_seconds{api}`：端到端耗时直方图；
- `pd_proxy_ttft_seconds{api}`：TTFT 直方图（流式）；
- `pd_proxy_prefill_seconds{api}`：prefill 阶段耗时（PD）；
- `pd_proxy_inflight_requests`：当前 inflight；
- `pd_proxy_backend_ready{backend}`：后端就绪（`prefill`/`decode`/`single`）。

新增指标：

- `gateway_active_requests{mode}`：当前活跃生成请求数；
- `gateway_prompt_tokens_total{mode}`：已报告 prompt tokens 累计；
- `gateway_completion_tokens_total{mode}`：已报告 completion tokens 累计；
- `gateway_cached_tokens_total{mode}`：已报告 cached prompt tokens 累计；
- `gateway_cache_hit_ratio{mode}`：`cached_tokens / prompt_tokens` 直方图。

注意：白名单透传接口目前只记录失败 WARNING，不计入生成请求的 `req=` 生命周期日志与 gateway 请求指标。

## 本地事件缓存与批量写入（SQLite spool）

默认 `PD_MONITOR_SPOOL_DIR` 为空：仅启用内存活跃表、完成历史（1024）和 SSE 事件环，不写磁盘。

配置 `PD_MONITOR_SPOOL_DIR=/tmp/gateway-events`（compose 已将 `${CACHE_ROOT}/gateway-events` 绑定到该目录，`root_init.sh` 负责属主/权限）后：

- 请求路径只在 `finalize` 时对内存队列 `put_nowait`，不等待磁盘与网络；
- 后台 `SpoolWriter` 按 `PD_MONITOR_BATCH_SIZE`（默认 200）或 `PD_MONITOR_FLUSH_INTERVAL_S`（默认 1s）批量写入 `/tmp/gateway-events/spool.db`（SQLite WAL，`synchronous=NORMAL`）；
- 内存队列大小 `PD_MONITOR_QUEUE_SIZE`（默认 8192），满时丢弃并计数 `enqueue_dropped_total`；
- spool 表 `gateway_events` 保存 `event_id`（主键，幂等）、`instance_id`、`seq`、`event_type`、`payload_json`、`created_at`、`bytes`、`attempts`、`next_retry_at`、`acked`、`acked_at` 等字段；
- spool 有界：`PD_MONITOR_SPOOL_MAX_EVENTS`（默认 100000）、`PD_MONITOR_SPOOL_MAX_BYTES`（默认 64m）、`PD_MONITOR_SPOOL_TTL`（默认 24h）；超限时先清已 ack，再删最旧未 ack 事件并计入 `dropped_total`；
- `PD_MONITOR_SPOOL_TTL` 支持纯秒数或 `s/m/h/d` 后缀（如 `24h`），由 `load_settings()` 在启动时解析；后台写入器约每 60 秒顺带执行一次 purge；
- 正常关闭时 `SpoolWriter` 通过哨兵先刷完已出队批次并 purge，随后由 `Gateway` lifespan 显式关闭 `SqliteSpool`（所有权在 Gateway，不在 writer）。

### 预留远程数据库导出

`shim/gateway/spool.py` 定义了 `EventSink` 协议与 `BatchExporter`：

- 具体数据库适配器实现 `async publish_batch(events)`；
- `BatchExporter` 从 SQLite spool `fetch_batch()`，按批调用 sink，成功 `ack()`，失败 `mark_failed()` 指数退避重试；
- 支持限速配置：`PD_MONITOR_MAX_EVENTS_PER_S`、`PD_MONITOR_MAX_BYTES_PER_S`、`PD_MONITOR_DB_TIMEOUT_S`；
- 当前仓库没有内置具体数据库 adapter（尚未指定目标数据库/驱动）；接入时只需新增 adapter 并在 gateway lifespan 中启动 `BatchExporter`，不影响请求路径、registry 与 HTTP 监控接口；
- 高压下数据库慢/断连时事件保留在本地 spool，由 TTL/容量策略兜底，不占用推理请求的时延与带宽。

## 配置项汇总

```bash
# HTTP/SSE 监控
PD_MONITOR=1
PD_MONITOR_TOKEN=
PD_MONITOR_HISTORY_SIZE=1024
PD_MONITOR_EVENT_RING_SIZE=2048
PD_MONITOR_SUBSCRIBER_QUEUE_SIZE=256

# 本地 spool（为空关闭）
PD_MONITOR_SPOOL_DIR=
PD_MONITOR_QUEUE_SIZE=8192
PD_MONITOR_BATCH_SIZE=200
PD_MONITOR_FLUSH_INTERVAL_S=1.0
PD_MONITOR_SPOOL_MAX_EVENTS=100000
PD_MONITOR_SPOOL_MAX_BYTES=64m
PD_MONITOR_SPOOL_TTL=24h

# 远程 exporter 预留限速
PD_MONITOR_MAX_EVENTS_PER_S=0
PD_MONITOR_MAX_BYTES_PER_S=0
PD_MONITOR_DB_TIMEOUT_S=2.0
```

`PD_MONITOR_INSTANCE_ID` 可覆盖 `instance_id`（默认取 `HOST_ID` / `COMPOSE_PROJECT_NAME` / hostname）。

## 调试记录配置汇总

```bash
# token capture（默认关闭）
PD_CAPTURE_TOKEN_IDS=0
PD_CAPTURE_DIR=/tmp/pd_capture
PD_CAPTURE_STORE_PROMPT=0
PD_CAPTURE_MAX_TEXT=200000
PD_CAPTURE_MAX_TOKENS=200000
PD_CAPTURE_VOCAB_SIZE=248320
PD_CAPTURE_MAX_BYTES=256m

# 重复/结巴现场（默认开启）
PD_REPETITION_WATCH=1
PD_REPETITION_DIR=/tmp/pd_repetition
PD_REPETITION_STORE_PROMPT=0
PD_REPETITION_SCAN_CHARS=4000
```

compose 的 `router.environment` 已显式透传 `PD_MONITOR*`、`PD_CAPTURE_*`（`PD_CAPTURE_DIR` 默认 `/tmp/pd_capture`）与 `PD_REPETITION_*` 等全部 gateway 环境变量，可直接在 `hosts/<host>/.env` 中覆盖（详见 [配置参考](configuration.md)）；修改后需重建 router 生效。`PD_REPETITION_DIR` 默认 `/tmp/pd_repetition` 位于容器可写层，若需宿主持久化请自行添加挂载；`PD_CAPTURE_DIR` 改到其他目录时也需同步调整 compose 的 `pd-capture` 挂载。
