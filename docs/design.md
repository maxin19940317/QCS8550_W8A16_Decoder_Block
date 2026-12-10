# 软件设计概述

## 目标

本工程实现从真实模型提取的一个完整量化 Decoder Block，运行目标为
QCS8550 / SM8550 的 Hexagon v73。工程覆盖短 KV decode、长 KV decode 和
T512 prefill，报告完整调用时延与独立数值参考误差，不把单 Block 结果表述为
完整模型生成吞吐。

## 数据格式

- 权重：逐输出通道有符号 INT8；
- 激活：逐 token 有符号 INT16；
- KV：FP32；
- 累加、缩放和输出提交遵循仓库内冻结契约。

## 默认执行路线

- q/k/v/o/gate/up/down 的整数点积使用 HMX；
- QK 和 AV 使用显式 HVX，并启用预取；
- 可见历史达到 64 行时，注意力头分给四个持久 worker；
- prefill 每次处理 8 个 token；
- prefill 的 SwiGLU 和 down 输入量化使用四个 worker；
- decode 不启用只适用于 prefill 的 FFN 中段拆分；
- softmax 保持现有 `expf`、求和和归一化顺序。

HVX 投影、标量 attention、关闭预取、单线程 attention、单 worker 和逐 token prefill
只作为显式回归变体存在，不与默认实现并列。

## 调用语义

成功调用必须一次性提交输出、新增 KV 和有效长度。任一步失败时，调用者可见
输出、已提交 KV 和有效长度保持不变。短 KV decode 逐步增长到 512；长 KV
decode 从冻结前缀继续增长 128 步；T512 prefill 一次提交 512 行 KV，随后
decode 必须能消费该缓存并把长度推进到 513。

## 证据边界

设备结论必须绑定源码提交、构建工具链、输入与权重哈希、设备身份、实际后端
和原始输出。未测项明确写为未测，主机模拟和源码可达性不能替代设备数据。

## 当前验收状态

晋级前的 HVX 动态路线已在提交 `6cc1386` 上完成 short、long 和 T512 prefill formal
验收，设备、构建、输入、参考、精度、KV 和性能项均通过。归档
`evidence/6cc1386-dynamic-formal.tar.gz` 已登记到 `artifacts/manifest.sha256`，详细数字见
`docs/common/evidence/migration-report.md`。HMX 默认路线已具备后端号 2 的验收路径，但当前
提交尚未登记新的 formal 归档；晋级依据和未测项见 `docs/dynamic/evidence/hmx-projection-probe.md`。
