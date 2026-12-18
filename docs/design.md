# 已知限制与设计取舍

本文档记录部署骨架的适用范围、已知限制与设计决策。架构见 [架构与仓库结构](architecture.md)，配置见 [配置参考](configuration.md)，运维见 [运行与维护](operations.md)。

## 已知限制

- 覆盖单机 1P1D 与单机单实例，不涉及多机调度与 Kubernetes。
- 面向 Ascend（`--quantization ascend`、`davinci*`、HCCL、Mooncake/AscendStore），不是跨加速器的通用部署方案。
- `vllm-router` 0.1.17 的 Mooncake 模式要求 prefill 在 8998 提供 `/query` bootstrap，而 vllm-ascend 的 `MooncakeConnectorV1` 不提供该接口。因此默认使用 `shim/gateway` 的 PD 拓扑进行 PD 编排；`router/Dockerfile` 保留给后续兼容版本。
- 单实例模式也经统一 gateway/router 对外提供服务，`S_PORT` 仅作为引擎内部端口；PD 专用的 `P_*` / `D_*` 配置会被忽略，`check.py` 也不会要求这些配置。
- 通过 router 白名单透传访问 Anthropic `/v1/messages` 的组合尚未在本骨架中验证，需要时请单独测试；不在显式白名单内的路径返回 404。
- `ROUTER_IMPL=layerwise` 仍是独立进程的过渡实现，尚未迁移到 `gateway` 的 `Topology` 协议，且仅适用于 PD 模式。
- 在部分早期 vllm-ascend 基线上，Qwen4Exp 的 token 级 prefill 图（`P_CAPTURE_MODE=PIECEWISE`）存在 capture/replay 几何不一致问题，可能导致 QSA/GBSA 元数据错位与输出异常。仓库模板默认已改为 `P_CAPTURE_MODE=NONE`；如需启用，应在目标镜像上单独验证（部分已验证部署会在排除早期问题后使用 `PIECEWISE` + 显式 `P_PREFILL_CAPTURE_TOKENS`）。
- `enable_flashcomm1=true`（SP-MoE）已在 Qwen4-35B-A3B / 8×A2 / TP4+EP4 / MTP K=3 上验证；在早期构建上需配合 `P_CAPTURE_MODE=NONE`，否则可能被上述 prefill 图问题掩盖（2026-12-15 实测两机部署同时使用 `PIECEWISE` 与 `flashcomm1=true`）。
- 项目使用 MIT License，详见 `LICENSE`。

## 设计取舍

- **一个推理实例一个容器**：每容器只运行一个 vLLM 推理进程，避免 shell supervisor 吞掉信号、退出码不可见以及重启策略失控；现由 `engine/log_dedupe.py` 作为轻量 Python supervisor 透明转发信号/退出码并做日志去重。
- **参数来自环境变量**：新增 vLLM 参数只需修改 `.env`，无需改动脚本；仅无法推导的参数进入映射表。
- **真实配置不进入 Git**：仓库仅保留模板与逻辑，避免将地址、路径与密钥写入公开历史。
- **不进行跨硬件抽象**：设备节点、连接器与镜像本身具有平台特性，过度抽象会增加排错难度。
- **PD 编排使用自研 shim 而非 vllm-router**：后者的 Mooncake 实现与 vllm-ascend 连接器不兼容；PD 拓扑直接使用 prefill 响应中的 `kv_transfer_params`，行为可预测。
- **单实例与 PD 共用一套编排**：通过 compose profile 切换，避免维护两份 compose；参数遵循 `COMMON_` / `S_` 约定，单实例入口为 `engine/single.sh`，与 `prefill` / `decode` 共用 `common.sh` / `build_args.sh` / `log_dedupe.py`。
- **统一 gateway + Topology 适配层**：对外接口契约、校验、取消、响应中继与观测由 `shim/gateway` 统一实现；PD 两跳、单实例一跳各自实现 `Topology` 协议。这样新增部署拓扑不需要复制或特判 HTTP 行为，也避免把拓扑差异泄漏到客户端接口。
