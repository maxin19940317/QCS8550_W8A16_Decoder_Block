# QNN P2 长 KV：AV 列和缓存候选（未晋级）

日期：2026-12-16。设备：QCS8550 / SM8550，CDSP，Hexagon v73，transport 1。
这是 fixed-only P2 性能候选的负向/不确定结果，不是官方 QNN 执行映射复刻结论。

## 假设与实现

fixed attention 的 AV gather 对每个 query head 都重新计算 `sum(v)`，但同一 KV head 下的
多个 query heads 共用 V 行。候选在固定 KV cache 中累计每通道的 converted-V 列和，
gather 时加上尚未提交的当前行，避免每个 head 重复扫描全部 V 行。候选同时覆盖
`fixed_block_write_kv`、truncate、成功提交、失败重试和 T512 prefill 后续 decode 的状态
维护；它只存在于本轮实验 build，代码已回滚。

## 正确性

两轮 P2 A→B→A→B（每轮均为 1 次 warm-up + 5 次正式 repetition）中，control 和 candidate
的 transport、status、magic、backend、worker count、KV length、`ok` 检查均通过。hidden/K/V
在所有 repetition 中逐字节一致。试验期间 fixed block simulator、T512 integration、
`fixed_block_truncate` 回放和 build-contract 测试通过。

## 性能观察

P2 workload 为 KV 3968→4096、每正式 repetition 128 次单 token RPC；control 为已验证的
QK reduce4 build，candidate 仅额外启用 AV 列和缓存。

| 口径 | control | AV cache candidate | 观察 |
| --- | ---: | ---: | --- |
| 含 profile 的 10 个正式 repetition：wall P50 | 1.018817470 s | 1.012058698 s | 范围明显重叠 |
| 含 profile 的 wall 范围 | 1.000633076–1.034347147 s | 0.987147867–1.034804168 s | 不足以判性能收益 |
| 不含 profile 的 10 个正式 repetition：wall P50 | 1.020584350 s | 1.019065082 s | 仅快 0.1489% |
| 不含 profile 的 wall 范围 | 1.000610215–1.036223853 s | 1.007621820–1.034904787 s | 明显重叠 |

Profile 中 `AV_WORK` 汇总的 attention-worker QTimer ticks 中位数从 **3,619,203** 降到
**2,502,780**（约 **30.85%**）；该值是跨 640 次调用累加的 worker ticks，不是独立 wall
时间，也不应与 `ATTENTION` 或完整调用时间直接相加。局部工作量下降没有转化成可复核的
完整调用收益；现有数据不能把这个差异归因为特定硬件瓶颈。

## 决策

**不保留 AV 列和缓存代码或 build flag。** 完整调用候选/对照分布重叠，不满足性能晋级
要求；额外状态维护的复杂度没有得到足够的端到端收益支持。profile ABBA 和未 profile ABBA
原始输出已归档至
[AV sum cache ABBA 归档](../../../artifacts/qnn-evidence/fixed-p2-av-sum-cache-abba-20261216.tar.gz)，
SHA-256 登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。

QK reduce4 的有效候选和官方 QNN P2 对照见
[QK reduce4 证据报告](./qnn-aligned-fixed-p2-qk-reduce4-20261216.md)。
