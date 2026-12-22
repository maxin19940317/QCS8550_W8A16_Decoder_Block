# Fixed T512 VTCM planner 与 activation residency

## 目标

将 review 中的 runtime 目标分层落地，目标不再是继续新增
`DECODER_BLOCK_FIXED_T512_XXX` 宏。首轮只合并已经通过范围证明和整块 ABBA 的
`PROJ_BLOCKS32`，并把 HMX 资源布局和 activation 生命周期收为内部 runtime 状态。

状态：**历史性能候选，生命周期修复后待重新验证**。VTCM planner 本身没有开关；activation
residency 属于现有 blocks32 数据面。默认实现、旧 DIRECT/HVX 候选和 fixed 精度
门均未改变。

## VTCM planner

生产 HMX 资源不再直接把 FFN group 额外 activation 槽的步长写成 `WEIGHT_AT`。
planner 对资源记录：

- activation low/high 平面、weight tile、result、HMX config 基址；
- grouped activation 的起点、槽步长、槽数量及总请求；
- 对齐与 `UINT32_MAX`、`SIZE_MAX` 溢出检查；
- 单 tile 的原布局和 request 不变。

group 4 的每个额外槽保存最大宽度下的一对 activation plane：
`4864/32×64×32×2 = 622,592 B`。原步长 `WEIGHT_AT` 已等于两片
activation plane 的大小，并不包含 weight 区；新旧槽步长和相同配置下的
VTCM 请求量相同。修正过程见文末记录。

planner 单测覆盖单槽布局、group 4 对齐、紧凑步长、`SIZE_MAX` 溢出和 0 tile。

## Activation residency

blocks32 projection 以 `(input pointer, width, rows)` 标识已驻留 activation。
同一次调用内：

- Q、K、V 共享 `rms1` 的 packed low/high activation；
- Gate、Up 共享 `rms2` 的 four-tile packed activation；
- 不同 input、width 或 rows 自动重打包；
- QK/AV attention 进入时失效 cache，防止 tile 间 stale activation。

这仍是 tile-group 内 residency，不是跨调用缓存。HMX projection 输出先写
session 的 INT32 blocks workspace，caller 重定标完成后才处理下一个 projection；
失败不提交 output 或 KV。

历史 fake-HMX 单测只模拟 pack count，并未验证真实 HMX 的 pack 或失效。
历史 full call 的最终码值一致不能覆盖原地改写、失败和重试。

## 最终 Runtime ABBA

构建仅差 blocks32 flag；两臂均使用 planner。设备为 QCS8550 / kalama、
transport 1，serial SHA-256
`8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
无客户端投档、未锁频，结果为 ADVISORY。

| 轮次 | p50 | 范围 |
| --- | ---: | ---: |
| A1 | 1797.113 ms | 1779.977–1827.510 |
| B1 | 1660.729 ms | 1644.880–1692.001 |
| B2 | 1690.577 ms | 1654.346–1714.036 |
| A2 | 1781.868 ms | 1769.426–1808.448 |
| A 合并 10 次 | 1784.796 ms | 1769.426–1827.510 |
| B 合并 10 次 | 1676.586 ms | 1644.880–1714.036 |

候选 pooled p50 减少 **108.210 ms / 6.063%**。四轮 144 张 prefill/next
hidden/K/V 与绑定 CPU reference 逐字节一致，状态成功、长度 512/513。
candidate 的单独 activation residency 收益低于本轮设备漂移，不能从本次 claim
独立加速；本轮只覆盖所测输入上的组合结果，不能证明生命周期安全。

control/candidate build identity：

- `53d64e3558b7eb873e13989e40238783abdce0e1887886b8f1aaadcbd6485dc5`
- `55d0f39e91a5f521187babda3707e39e46ef2018b9c64a12ab9b64ff9422ef25`

## 目标完成度

| 目标 | 当前状态 |
| --- | --- |
| Weight 搬运一次，计算多组 Activation | FFN group 4 已做；QKV/O 仍逐 tile |
| Activation Packing 一次 | Q/K/V 与 Gate/Up 已共享；Down 单独 |
| 无完整 INT64 中间矩阵 | blocks32 candidate 已满足；非候选路径保留 INT64 |
| Tile 级 Requantization 直接 U16 | **未完成**，当前仍是 rows workspace 后并行 requant |
| 硬件友好布局 | INT32 blocks/分 plane activation 已完成 |
| HMX/HVX/DMA 并行 | **未完成**，当前仍由同步 HMX 路径驱动 |
| 逐节点精度验证 | 保留；dump/fixture/CPU reference 未删 |

下一阶段只推进“tile 级 blocks → U16 epilogue”，不新增新宏、DIRECT 变体或
DMA scheduler。先用现有 blocks32 buffer 做 32/128-lane 向量重定标，保留范围外
fallback。DMA/HMX/HVX overlap 要等 epilogue 仍有剩余空间且 API ownership 可证实后，
再做独立 probe。

主机/HMX/simulator/planner/residency 及 failure-atomicity 测试通过；dynamic
默认反汇编保持 114 函数一致。stack 仍为 5672/1936 B。

## 修正记录（2026-12-18）

原报告错误声称 group 4 减少 466,944 B。复核归档
`source/t512-proj-blocks32-abba-20261218.tar.gz`（SHA-256
`df1189af7294b8e292e8924394bcae26e4693a1649395c810e1fdab263143382`）中
旧源码的 `WEIGHT_AT = HI_AT + MAX_WIDTH / TILE * ACT_TILE = 2 * HI_AT`；
新 planner 的 `grouped_stride = 2 * HI_AT`。因此新旧额外槽均为 622,592 B，
三个额外槽合计差值为 **0 B**。上述历史 ABBA 数字未改变。

历史 residency 仅以指针、宽度、行数判断命中，不能证明内容不变；尤其不能
根据最终输出一致断言失败重试或真实 pack 失效均已覆盖。相关代码改为仅在
Q/K/V 和 Gate/Up 明确作用域内复用，修复后的设备性能及实际覆盖另行验证。

## 作用域修复后的真机 profile（2026-12-18）

路线为 fixed，空 KV T512 prefill，接位置 512 decode。显式 blocks32 候选中，
Q/K/V 与 Gate/Up 各自开始和结束复用作用域；单独调用不复用。失败及 unlock
结束作用域。真实 HMX 指令模拟器以裁剪形状覆盖 Q/K/V 共享、group 4 Gate/Up、
作用域外同地址改写及错误后重试；fake 测试的 pack count 仅验证作用域逻辑，
不代表真实硬件搬运计数。设备端 group 4 独立检查、attention 中断和故障注入
尚未覆盖。

使用 QCS8550 / kalama、transport 1，未锁频，profile 为诊断数据而非无插桩
性能结论。输入四项均核对 manifest，build identity SHA-256 为
`93a25ec719ee80be3f1a00bc2088f9cbfd8f1752f4e55914ab7cc9c411ede3f9`。
一次预热、五次测量，完整调用 wall p50/min/max 为
`1660.639 / 1640.433 / 1707.973 ms`。六轮 prefill/next 的 36 张最终
hidden/K/V 张量与已登记归档内的 CPU 参考逐字节一致；不代表所有中间节点通过。

下表为 rep1–5、`L=0` 的各列独立 p50，按 19.2 MHz 将 QTimer ticks 转为 ms。
`*_WORK` 是嵌套诊断，不可与外层段相加；各列 p50 也不能相加当作总 p50。

| 字段 | p50 ms |
| --- | ---: |
| PREP（RMS） | 258.922 |
| PROJECT | 372.807 |
| BIAS_ROPE | 277.818 |
| MIDDLE（输入和残差等） | 192.413 |
| SWIGLU | 93.010 |
| QKV_BIAS_WORK（投影 HMX） | 63.200 |
| ROPE_WORK（投影重定标） | 309.458 |
| QK_WORK | 139.234 |
| AV_WORK | 107.361 |
| INPUT_CHECK / INPUT_ENCODE | 3.518 / 59.965 |
| RESIDUAL1_WORK / RESIDUAL2_WORK | 62.292 / 67.071 |
| AV_PACK / HMX / READBACK / REQUANT | 8.511 / 0.263 / 0.419 / 96.770 |

原始日志为 `run/prefill/raw/profile.tsv`，SHA-256
`055fba8e35f98363867881275be82ea573d3350513f9ae61f19560e4e54c3eaa`。
归档 `source/t512-scoped-residency-profile-20261218.tar.gz` 的 SHA-256 为
`46af906ba3f43e798939906061ae05369b81cda0997f925b5a38f478f30a001c`，
包含采集目录、执行件、构建身份、对应源码及参考张量。只采集 prefill 场景，
通用完整结果包校验器因缺少其他场景拒绝该包；本记录不称其为 formal 验收。

主机测试、HMX 模拟器和 T512 调度测试通过；dynamic 默认 114 个函数规范化
反汇编一致。profile 构建 stack 为 5896 / 1936 B。tile 级 U16 epilogue、
通用 lifetime planner 和 DMA/HMX/HVX overlap 尚未实现或验收；本次没有新的整块
交错 A/B，不能声称作用域修复带来加速。

随后重定标边界检查发现 `partial + channel.blocks` 在检查乘 256 的范围之前
可能发生 INT64 有符号溢出。UBSan 复现后已在加法前检查上下界，并测试正负
溢出时不提交输出；修复后的 UBSan、重定标及 T512 调度测试通过。
上述 profile 采集于该安全修复之前，不代表修复后构建的实测性能。

复验：

```bash
PYTHONPATH=tools/fixed:tools/common python3 tools/fixed/replay_t512_proj_blocks.py \
  artifacts/source/t512-runtime-vtcm-residency-20261218.tar.gz
```
