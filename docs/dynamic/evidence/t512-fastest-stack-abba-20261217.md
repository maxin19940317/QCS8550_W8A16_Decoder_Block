# Dynamic T512 最快候选全场景 ABBA 复测

## 结论与状态

路线为 `dynamic_a16_v1`。当前状态：**性能候选，未晋级默认**。

在当前源码快照和 QCS8550 验收设备上，对当前无变体开关默认构建与 2026-12-14
最快 T512 候选栈进行无 profile 的 A1 → B1 → B2 → A2 全场景复测。候选在 short、
long、T512 的完整调用 p50 均更快，三场景 CPU reference 精度门通过，K/V 逐字节一致。

候选仍使用显式实验构建开关；此外，当前工作树中的 `src/common/linear_hvx.c`
与 `build-identity.txt` 所记 `source_commit` 不一致。因此验收器的 `build` 项未通过，
本报告不把候选称为正式默认，也不据此更新正式基线。

## 构建、设备与输入身份

- 代码提交字段：`7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`；两臂由同一当前工作树构建。
- Control build identity SHA-256：
  `91d2b865a89268711bcc02135c33dad188599d45a231b1592f4d016d854e4689`。
- Candidate build identity SHA-256：
  `4223b4d2dc65377cc0f7ae218227c0669813173cad796e9635cb25dab29bca45`。
- Control 不含变体开关。Candidate 额外启用：
  `PREFILL_BLOCK=32`、`T512_PREFILL_64`、`T512_ATTN_BATCH=3`、
  `T512_PROJ_OPT=2`、`T512_PREP`、`QNT_EXACT`、`TAIL_EXACT`、`RES_EXACT`、
  `T512_SOFTMAX_HVX`、`T512_SWIGLU_HVX`、`T512_SWIGLU_RECIP`、
  `T512_QK16_HMX`、`T512_ROPE_PAR`。
- Candidate stack audit：主调用链 5416/8192 B，worker 链 3744/4096 B。
- 设备：QCS8550 / kalama，transport 1，fingerprint
  `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`；
  serial SHA-256 `8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
- `weights.bin`、`constants.bin`、`hidden_short.f32`、`hidden_long.f32`、
  `hidden_next.f32` 均与 `artifacts/manifest.sha256` 匹配。

## 采集与完整调用结果

每次运行均为 formal 模式：每场景 1 次预热、5 次有效采样。顺序 A1(control) →
B1(candidate) → B2(candidate) → A2(control)。每臂每场景合并 10 个有效样本，
按完整序列/整片调用计时；逐样本先累加序列内所有调用区间，再取中位数。
设备未锁频，结果为 ADVISORY。

| 场景 | Control p50 (ms) | Candidate p50 (ms) | 差值 (ms) | Candidate 变化 |
| --- | ---: | ---: | ---: | ---: |
| short 0→512 | 2411.244 | 1885.503 | -525.740 | -21.80% |
| long 3968→4096 | 943.296 | 820.147 | -123.148 | -13.06% |
| T512 prefill | 627.553 | 117.389 | -510.164 | -81.29% |

| 场景 | Control 范围 (ms) | Candidate 范围 (ms) |
| --- | ---: | ---: |
| short | 2394.829–2422.124 | 1837.141–1918.785 |
| long | 925.138–952.457 | 809.768–828.130 |
| T512 prefill | 618.114–630.459 | 112.143–122.345 |

Candidate 分别通过三场景 accuracy 与 KV 门：

| 场景 | 最大 relative L2 | 最大 max_abs | 超限行数 | K/V |
| --- | ---: | ---: | ---: | --- |
| short | 6.23885e-05 | 0.000192642 | 0 | 逐字节一致 |
| long | 5.20251e-05 | 0.000216007 | 0 | 逐字节一致 |
| T512 prefill | 1.19494e-04 | 0.000479698 | 0 | 逐字节一致 |

各调用 status 为 0、backend 为 2、workers 为 4；prefill 与后续 decode 的提交长度
分别为 512 和 513。

## 验收结果与阻塞

四次结果均通过 collection、bundle、device、inputs、reference、environment、三场景
accuracy、KV 和 performance 项。总结论未通过的原因是：

- Control：`src/common/linear_hvx.c differs from commit 7c218fbcf0fa`。
- Candidate：`not the default build`，因为上述候选开关仍在构建 flags 中。

因此目前不移除候选开关、不改变默认配置。待共享源码身份可验收后，应把经过验证的
候选栈转为无开关默认配置、重建并完成 formal acceptance；不能用本次候选 build 的
PASS 子项替代无开关默认构建验收。

## 归档

原始四臂输出、CPU reference、summary、构建身份/执行件、源码快照和内部成员哈希清单：

- 归档：`source/t512-fastest-stack-abba-20261217-source.tar.gz`
- SHA-256：`9e14fc4a62c0ccc808f7e5cfcd3e2d70b400827243a8703fa4990724fdc34bbb`
- 内部 `archive-manifest.sha256` SHA-256：
  `26801a65aca471bcf3cb323525a1253035a530e1cb1c36aac8276185922ea7b8`
- 内部成员哈希已逐项复验。
