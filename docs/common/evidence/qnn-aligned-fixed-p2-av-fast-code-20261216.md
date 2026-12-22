# QNN P2 长 KV：AV 输出 fast-code 候选

日期：2026-12-16。设备：QCS8550 / kalama，transport 1。只测 P2 长 KV decode，
KV 3968→4096；每个 repetition 包含 128 次完整单 token RPC。本实验不代表全模型吞吐，
也不构成 QNN 性能对齐完成。

## 假设与实现

`fixed_attention.c::gather()` 对每个 AV 输出调用 `fixed_product_code()`，其中包含嵌套
FP64 `floor`。候选在显式 fixed-only `DECODER_BLOCK_FIXED_AV_FAST_CODE` 下调用已有的
`fixed_product_code_fast()`；超出精确整数转换范围时仍回退原实现。候选只改变该量化路径，
其余 fixed P2 优化开关与 control 相同。实验后已移除候选代码、开关和测试，默认实现未变。

## 身份与方法

- control / candidate 使用同一当前源码、同一组 P2 输入、同一 QCS8550 和 transport 1；
  candidate 仅比 control 多 `DECODER_BLOCK_FIXED_AV_FAST_CODE`。
- 顺序为两轮交错：**A1→B1→B2→A2**，随后 **B3→A3→A4→B4**。每个 run 丢弃 rep0
  warm-up，取 rep1–5；每臂每轮 10 个正式样本，pooled 每臂 20 个。
- P2 输入均匹配 `artifacts/manifest.sha256`：

| 输入 | SHA-256 |
| --- | --- |
| `hidden_long.f32` | `cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688` |
| `fixed_weights.bin` | `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af` |
| `fixed_c4096.bin` | `e7e363e6fefc604c342cd20297e9ad0c78743cf8d05b30ab9565932d07de0fff` |
| `fixed_prefix_k.u16` | `1e9319772314928d92d318573076a1ca599e100d4418fdbc9a78acc219c6d1b6` |
| `fixed_prefix_v.u16` | `2fe7329e0cb15bb248a87e61635689243a89d70712a6de47294de4e7e333df17` |

- 数值 reference 为 manifest 登记的 QNN formal archive，SHA-256
  `fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`。
  逐 repetition 调用仓库 `summarize.judge_fixed_numeric` 与
  [fixed 数值契约](../../../contracts/fixed/qnn_aligned_numeric.json)；
  完整调用轨迹调用 `summarize.read_fixed_trace` 验证 transport、status、backend、worker、
  KV length 和成功提交状态。HTP clocks 未锁定/记录，性能结论限于本轮 fixed A/B，仍为
  advisory。
- 完整 build identity、候选源快照、8 个原始设备 bundle、验证 JSON 与输入/设备记录见
  [实验归档](../../../artifacts/qnn-evidence/fixed-p2-av-fast-code-abba-20261216.tar.gz)，
  SHA-256 `7ea667eabee2e7412307a5be3502e1155f8c1af97bf732116ed68292fc743d12`；
  哈希登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。

## 数值与完整调用结果

8 个 formal bundle 的 144 组 repetition/tensor 数值检查全部通过；hidden、K、V 在所有
repetition 和两臂间逐字节相同，并与此前通过 QNN 数值门的 fixed P2 B1 输出逐字节一致。
所有 6 个 repetition（含 warm-up）均通过调用轨迹检查。唯一输出 SHA-256：

| 张量 | SHA-256 | 最坏 relative L2 | median relative L2 | max abs | 拒绝行 |
| --- | --- | ---: | ---: | ---: | ---: |
| hidden_out | `0e8c31e4944ad7acdf66d0a5dac134135c318e33b119da9e854a347252628d21` | 0.00153943355 | 0.000429485822 | 0.00444739911 | 0 |
| K | `2d2bd08545691fd4ab21ba3b1abf90769984a85d3ca5860c0518ccf65a1b0e56` | 0.0000908273552 | 0.0000528445837 | 0.000960927573 | 0 |
| V | `c4918c44daf5cab5eb33dfe952d23798824587ddf7c6302c21159e7211899590` | 0.000195677 | 0.0000531942885 | 0.000340761762 | 0 |

| 轮次 | control P50 | candidate P50 | candidate 变化 |
| --- | ---: | ---: | ---: |
| 第 1 轮 ABBA，10 样本/臂 | 891.877341 ms | 897.377606 ms | 慢 0.6167% |
| 第 2 轮 BAAB，10 样本/臂 | 892.326688 ms | 891.593591 ms | 快 0.0822% |
| pooled，20 样本/臂 | 892.326688 ms | 894.998484 ms | **慢 0.2994%** |
| pooled 范围 | 866.549312–933.130993 ms | 850.795774–920.660314 ms | 重叠 |

pooled 结果没有完整调用收益，两个交错轮次方向也不一致，因此拒绝该候选。对上一份
QNN/fixed P2 交错报告中的 QNN P50 812.989524 ms，candidate 的跨批次观察差距约慢
10.0873%；此值不是本轮同步 QNN 对照，且 clocks 未锁定，不作为资格结论。

## 决策与限制

`DECODER_BLOCK_FIXED_AV_FAST_CODE` 不保留，也不晋级默认；QNN 性能对齐仍未完成。普通
fixed service/host、Hexagon simulator、QK fast quantization 单测和 build-contract 在回退
后通过。固定路线 `summarize.py` 的全 bundle acceptance 不用于本次 P2-only 判定：它当前
要求完整固定输入集合并把 build flags 限制为 route flag；本报告改用其中的数值与轨迹
判定函数，对正式 P2 张量逐项复算。

下一步应转向其他经 profile 证据支持的瓶颈，不再继续 AV 输出量化微调；保持同一输入身份、
单变量候选、逐 repetition 数值门和完整调用 A/B 停止门。
