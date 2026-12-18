# 文档索引

- [架构与仓库结构](architecture.md)：统一网关、PD / 单实例拓扑、接口契约、依赖注入与测试组织说明。
- [日志与监控](logging.md)：引擎与 gateway 日志格式、字段口径、指标、调试 capture 与监控接入点。
- [配置参考](configuration.md)：三层环境变量、参数命名约定、路径约定、源码分支切换、额外 Python 包、additional-config 叠加与 KV 连接器选择。
- [单实例部署](single-instance.md)：单实例模式切换、与 PD 模式的差异，以及 Qwen3.8-Flash-Next 参考配置。
- [性能诊断与测量记录](performance.md)：bench / profile / collect 的使用方式，以及一次历史测量记录（不具通用参考性）。
- [运行与维护](operations.md)：前置条件、常用命令、启动与关闭语义、关键运行约束、推送前检查。
- [故障排查](troubleshooting.md)：常见故障现象与排查方向。
- [已知限制与设计取舍](design.md)：适用范围、已知限制与设计决策。
