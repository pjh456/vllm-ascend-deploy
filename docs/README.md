# 文档索引

- [架构与仓库结构](architecture.md)：统一网关与拓扑适配层、对外接口契约、目录结构、测试与可测试性设计。
- [配置参考](configuration.md)：环境变量分层、参数命名约定、路径、分支固定、额外 Python 包、additional-config、KV 连接器与 gateway 运行参数。
- [日志与监控](logging.md)：引擎与 gateway 日志分层/字段、`/monitor/*` API、指标、capture、spool 与 DB exporter。
- [运行与维护](operations.md)：前置条件、常用命令、启动/关闭语义、健康检查、权限/缓存/大页运维、本地测试与推送前检查。
- [单实例部署](single-instance.md)：单实例差异、迁移步骤与参考配置。
- [性能诊断与测量记录](performance.md)：`make perf` 使用方法与一次历史测量记录。
- [故障排查](troubleshooting.md)：常见故障现象与排查方向。
- [已知限制与设计取舍](design.md)：适用范围、已知限制与设计决策。
