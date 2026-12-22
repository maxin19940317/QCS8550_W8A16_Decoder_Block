# Fixed T512 重定标通道范围预检查

## 问题与候选

路线为 `qnn_aligned_fixed_a16_v1`，场景为空 KV T512 prefill，接位置 512
decode。上轮修复 INT64 加法溢出时，对每个元素做加法及乘 256 的范围检查。
本轮假设：先按通道证明所有 INT32 partial 都安全，可以去掉常见通道的逐元素
范围检查；边界外通道逐元素预检查，仍保留合法抵消和失败不提交。

对 `a ∈ [INT32_MIN, INT32_MAX]`、通道修正 `b`，若
`INT64_MIN/256 - INT32_MIN ≤ b ≤ INT64_MAX/256 - INT32_MAX`，
则 `a+b` 和 `(a+b)×256` 对所有 partial 都可表示。否则先对该通道实际各行
检查加法和乘法范围，再执行原有重定标及 binary64 回退。

候选仍属于显式 `DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32` 数据面，未改默认。
对照组为同一候选的逐元素安全检查版本；两臂 DSP flags 相同，30 个非构建产物
身份条目中仅 `fixed_prefill_kernels.c` 不同。对照源码按构建哈希重建并纳入归档。
正确性门为最终张量逐字节一致、正常状态及 KV 长度，性能以无 profile 完整调用
交错结果判断；未过正确性门不比较性能。

## 正确性与资源

- UBSan 复现原始加法溢出，修复后通过；覆盖 INT64 上下溢出、合法抵消及输出
  不变。`test_fixed_prefill_kernels.sh` 和 `test_fixed_prefill.sh` 通过。
- ABBA 四轮与单独 profile 共 30 次 prefill/next，180 张最终 hidden/K/V
  与 manifest 绑定的独立 CPU 参考逐字节一致；状态均为 0、长度为 512/513。
  本次没有独立七投影全尺寸逐节点探针，也没有设备端故障注入。
- 未插桩构建的主链/worker stack 为 5672/1936 B；dynamic 默认 114 个函数
  规范化反汇编一致。

## 真机 ABBA

设备 QCS8550 / kalama、transport 1，未锁频、无客户端性能投档。每轮 rep0
预热，rep1–5 记录完整调用 wall；顺序 A1 → B1 → B2 → A2。
结果为 ADVISORY，不能当作其他输入、场景或正式基线。

| 轮次 | 五次样本 ms | p50 ms |
| --- | --- | ---: |
| A1 | 1761.360, 1745.611, 1746.713, 1750.334, 1699.327 | 1746.713 |
| B1 | 1628.109, 1630.653, 1669.508, 1682.580, 1632.301 | 1632.301 |
| B2 | 1646.940, 1663.682, 1661.123, 1645.790, 1663.545 | 1661.123 |
| A2 | 1761.795, 1790.240, 1741.067, 1772.781, 1772.230 | 1772.230 |
| 每臂合并 10 次 | — | A 1755.847 / B 1654.031 |

合并 p50 降低 101.815 ms（5.799%），仅相对于逐元素安全检查版本；不能与更早
未检查溢出的版本当作同快照 A/B。状态为**性能候选，未晋级默认**。

## 候选 profile

独立 profile 轮 p50/min/max 为 1645.857/1621.920/1667.636 ms。各列为 rep1–5、
`L=0` 的独立 p50，按 19.2 MHz 换算。嵌套字段不可重复相加，各列 p50 也不能相加
当作完整调用 p50。

| 字段 | p50 ms |
| --- | ---: |
| PREP（RMS） | 257.759 |
| PROJECT | 356.234 |
| BIAS_ROPE | 288.852 |
| MIDDLE（输入和残差等） | 192.888 |
| SWIGLU | 93.475 |
| QKV_BIAS_WORK（投影 HMX 相关路径） | 63.988 |
| ROPE_WORK（投影重定标） | 293.505 |
| QK_WORK / AV_WORK | 140.384 / 107.422 |
| INPUT_CHECK / INPUT_ENCODE | 3.567 / 60.807 |
| RESIDUAL1_WORK / RESIDUAL2_WORK | 62.359 / 66.669 |

逐样本计算 `QKV_BIAS_WORK / (QKV_BIAS_WORK + ROPE_WORK)` 的中位数为
17.574%；此字段包含 HMX 周边工作，不能称为 HMX 硬件 active time。
硬件可持续上限、频率及同窗 PMU 活动均未测，不能据此推导硬件利用率或 45 ms
目标可行性。

## 身份与复验

- A/B build identity SHA-256：`53b8f2fd075c768eeab13f9316a941cc40b25f92e8ff72096955aa2c3ef26651` /
  `b5e37282909a1bebee6e923e088622b54e592ab9d3f6ec6b529a8af8cf249cf2`。
- Profile build identity SHA-256：`27adaed0a7d7e7369276df4ece9a8cafc7567e7e496de32a68247875465f0262`。
- Profile 原始日志 `runs/profile/prefill/raw/profile.tsv` SHA-256：
  `0d119bcf67a538394c4289261cb4d0ca5a92e4bea7dae33ad5d5a5a79b4af6fb`。
- 归档 `source/t512-requant-channel-precheck-abba-20261218.tar.gz` SHA-256：
  `1270227429e003a19d4afa1918bb352c79621a0f1994fac8a6fc773b3ae93c82`；
  含源码、参考、执行件、构建身份、完整原始输出和设备记录。

本次只有 prefill 场景，通用完整结果包校验器不接受此子集，不能称为正式验收。
下一步先对新的批量重定标实现做真实七投影逐码与计时探针，再决定是否接整块；
不重复已回退的旧宽乘 HVX 或标量 DIRECT。DMA scheduler 与 HMX micro-kernel
暂不作为主要优化方向。
