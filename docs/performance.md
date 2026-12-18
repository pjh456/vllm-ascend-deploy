# 性能诊断与测量记录

本文档描述性能诊断工具 `make perf` 的使用方式，并归档一次历史测量结果。部署命令见 [运行与维护](operations.md)，配置见 [配置参考](configuration.md)。

## 性能诊断

性能分析通常需要回答三个问题：吞吐量、单步耗时、计算图是否命中。`make perf` 为这三个问题提供统一入口，依赖宿主机 `python3` 与 `requests`，无需在容器内安装额外组件。

### 指标采集

```bash
# 单流解码速度：TTFT / TPOT / ITL
make perf HOST=node1 ARGS="bench --input-len 1024 --output-len 128 --concurrency 1 --num-prompts 8"
# 总吞吐：并发放大
make perf HOST=node1 ARGS="bench --input-len 1024 --output-len 128 --concurrency 8 --num-prompts 32"
```

`/health` 通过并不表示引擎已完成预热。首次请求可能触发 JIT 编译与建图，长 prompt 的 TTFT 可能达到 1–2 分钟。`bench` / `sweep` / `profile` 默认先执行 warmup（8192 与 1024 两种输入长度，内容带随机 tag，避免命中正式压测的前缀缓存）。可通过 `WARMUP_LENS=4096,1024` 调整，或设置 `NO_WARMUP=1` 跳过。也可单独执行 `make perf HOST=node1 ARGS=warmup`。

输出包括 `ttft_ms_p50/p90`、`tpot_ms_p50/p90`（每 token 平均间隔）、`chunk_ms_p50`（SSE chunk 间隔，即一个引擎 step 的耗时）、`tokens_per_chunk`（单步输出 token 数，等于投机解码的平均接受长度）、`output_tokens_per_s` 与 `decode_tokens_per_s_per_seq`。所有请求均带 `ignore_eos`，输出长度固定，便于横向比较。

token 数取自服务端 `usage.completion_tokens`，而非 chunk 数。启用投机解码后，一个 chunk 可能包含多个 token，按 chunk 数计算会显著低估吞吐。

### 图覆盖与单步耗时

在 `.env` 中增加以下参数，并重建服务：

| 变量 | 参数 | 作用 |
|---|---|---|
| `COMMON_CUDAGRAPH_METRICS=true` | `--cudagraph-metrics` | 每个日志周期报告解码实际命中的 cudagraph 档位；未命中时退回 eager/piecewise，性能明显下降 |
| `COMMON_PER_REQUEST_SPEC_DECODE_METRICS=summary` | `--per-request-spec-decode-metrics summary` | 输出每请求的投机接受情况 |
| `COMMON_ENABLE_LOGGING_ITERATION_DETAILS=true` | `--enable-logging-iteration-details` | 输出每步的 ctx/gen 请求数、token 数与 `elapsed_ms`，用于区分引擎空转与模型计算慢 |

服务端每 10 秒输出的 stats 行包含 `Speculative metrics: Draft acceptance rate` 与 `Running/Waiting`。可使用 `make perf HOST=node1 ARGS=logstats` 实时查看。

### 算子级 trace

```bash
cp hosts/profiler.json.example hosts/node1/profiler.json
# hosts/node1/.env（单实例）
S_PROFILER_CONFIG=@/opt/vllm/hosts/node1/profiler.json
# PD 模式按需配置 P_PROFILER_CONFIG / D_PROFILER_CONFIG（可分别用 profiler-p.json / profiler-d.json）
make up-service HOST=node1 SERVICE=single     # --profiler-config 仅在重建后生效；PD 用 prefill/decode

make perf HOST=node1 ARGS="profile --input-len 256 --output-len 32 --concurrency 1 --num-prompts 4"
```

`profile` 会依次执行 `POST /start_profile`、固定负载、`POST /stop_profile`，trace 写入 `torch_profiler_dir`（默认 `/root/.cache/vllm-profiles`，宿主机为 `${CACHE_ROOT}/vllm-profiles`）。每个 rank 一个目录，包含 CPU 与 NPU 活动、aclnn 算子名与耗时，以及 HCCL 通信算子。脚本随后通过 `scripts/trace_top.py` 按总耗时排序本次 trace 的 top-N 算子，并汇总集合通信占比。查看其他 rank 时可手动执行 `python3 scripts/trace_top.py <trace 目录> --top 30`。

注意事项：

- `--profiler-config` 仅安装 profiler，未调用 `/start_profile` 时没有额外开销，可长期保留。
- trace 期间时序会失真，仅用于定位热点，不应使用该时段的吞吐数据。
- 与 `additional_config.msmonitor_use_daemon` 互斥。
- Ascend 上 `torch_profiler_with_stack` 开销较大，`profiler.json.example` 中默认关闭。

### 现场取证

```bash
make perf HOST=node1 ARGS=collect      # 输出到 perf-reports/<ts>/
```

该命令采集启动参数、环境变量、vllm 与 vllm-ascend 的 commit、`/metrics` 关键指标、warning 汇总、stats 尾部与 `npu-smi` 利用率，用于判断瓶颈位于通信、计算图命中、主机侧同步还是算子本身。启动日志中的 `Available KV cache memory: X GiB` 决定并发上限，与单步延迟是两个独立指标，应同时记录。

## 历史测量记录

> **该测量不具备通用参考性。** 以下数据仅记录一次特定环境下的结果，硬件、镜像、模型权重、并发模式与配置变化都会显著改变数值。不得将其作为性能验收或容量规划依据。

测量条件：

- 镜像：`ascendai/vllm-ascend:v0.32.0rc1-openeuler`
- 并行配置：TP8 + EP8 + DP1
- `max_model_len=262144`，`block-size=512`
- `max_num_seqs=32`，`max_num_batched_tokens=8192`
- `FULL_DECODE_ONLY` + `npugraph_ex`
- MTP `num_speculative_tokens=3`
- KV 池：`memcache`
- 所有数据均在 `perf.sh` 预热之后测得

解码（1024 prompt / 128 输出，`make perf HOST=node1 ARGS=sweep`）：

| 并发 | 总吞吐 | 单流 | TTFT p50 | TPOT p50 | 每步耗时 | 每步 token |
|---|---|---|---|---|---|---|
| 1 | 27 | 54.6 tok/s | 1.01 s | 18.3 ms | 52.7 ms | 2.63 |
| 8 | 156 | 26.6 | 1.55 s | 37.7 ms | 59.9 ms | 2.72 |
| 32 | 314 | 15.6 | 4.21 s | 64.1 ms | 87.2 ms | 2.76 |

`max_num_seqs=32` 为该次测量的并发上限。每步 token 数即 MTP 的平均接受长度（草稿接受率约 0.55–0.6）。

TTFT / prefill（c=1）：固定开销约 0.8 s，之后约为 62k tok/s 的 prefill 速率。

| prompt | TTFT p50 |
|---|---|
| 1k | 1.01 s |
| 8k | 0.88 s |
| 32k | 1.28 s |

该次测量中，长上下文场景（20k–100k）的 TTFT 主要受固定开销与 prefill 速率影响，调整 `max_num_batched_tokens` 对体感改善有限。

单步 53 ms 的构成（`profile` 抓取 decode-only trace，100 step，rank0）：AI Core 算子 35 ms + HCCL 14 ms，设备利用率 97%（非空转）。其中 `MatMulV2` 每步 484 次、平均 16 µs；MoE 6.3 ms；索引搬运类算子（Slice/Cast/Index/IndexCheck）3.8 ms。

`enable_flashcomm1`（SP MoE）开关在该次测量中处于噪声范围：c=1 开启快 14%，c=8 关闭快 17%，c=32 开启快 8%。关闭后每步慢 8%–13%，但每步 token 数多 6%–14%，两者相互抵消。性能持平的情况下建议保持 `false`：上游 `vllm/models/qwen4_exp/amd/model.py` 对 HC+SP 直接抛出 `NotImplementedError`。
