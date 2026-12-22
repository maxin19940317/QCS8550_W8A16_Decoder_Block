# T512 QNN 与 fixed 内存路径分阶段核对

## 范围和方法

比较空 KV 的 T512 prefill，关注五条 QNN 内存 counter 与 fixed 搬运路径的
**结构差异**，不是数值验收或性能 A/B。QNN 是单次详细 optrace：
`02ca7e67192df16158c999e78c3e18592dcfdc232311fec4fce02eb733b31f11`，
身份和输入见 [T512 QNN 报告](../../dynamic/evidence/t512-qnn-comparison.md)。
fixed 是上轮含 `AV_PANEL`、`FFN_GROUP=4` 的实验组合，build identity
`22a64adbfb6b85cdf6613fecc4a77ff26a70f392290db801284f0673ea291bc8`，
不是默认构建。其输入、设备、输出及源码快照见
[fixed 内存报告](t512-memory-observation-20261217.md)。
尚未建立两次采集之间完整的输入、投档和计时边界一致性，不据此比较性能。

QNN 实例使用 `pid != 0` 且正持续时间的 8,144 条，排除 `pid=0` 的镜像视图；
按 graph node 名分组。下列数量是 trace 事件数，不是硬件提交次数，也不表示
互斥时间。counter 是 `pid=0, tid=0` 的时间线记录，定义及是否为累计值尚未确认。
峰值处的事件仅表示时间重合，不表示该节点造成全部计数。
[V2 测试记录](../../../src/qwen_w8a16_v2/test_results.txt)是两 token 合成输入的
功能测试，不是 T512 真机内存计数或 QNN 中间码验证。

## 逐阶段核对

| 阶段 | QNN trace 的直接观察 | fixed 候选中已绑定源码的路径 | 结论与缺口 |
| --- | --- | --- | --- |
| Q/K/V 投影 | `q_matmul` 有 4 条、`k_matmul` 和 `v_matmul` 各 1 条 `q::ConvLayer_s1.opt`；输出为 QUInt16。 | 8 个 64 行 tile 分别做 Q、K、V；两路 U8 平面计算，读回后合并到 INT64 并重定标。 | 粒度与中间存储不同；trace 事件数和 fixed 函数调用数不可直接比较。 |
| K/V 与 QK | `qk` 有 56 条 `q::ConvLayer_s1.opt`，输出形状均为 `1×8×32×256`；另有 28 条 SlicePad。 | K/V 先转 U8；QK 按 64 行及 14 个 head 执行。未启用 KV panels，代码按 tile、KV group 对可见 K 重新打包。 | 存在布局和分块差异；各自实际内存事务与数值中间码尚无同口径对照。 |
| scale / mask / 布局 | `scaled_qk_nfc` 有 672 条 SlicePad、96 条 Concat、各 311 条 DramToTcm 和 TcmToDram。 | 对 tile 中的 QK 结果使用 score lookup，再交给 softmax；不构造与这些 graph node 一一对应的完整中间张量。 | QNN 图上的布局/搬运节点与 fixed 融合路径明显不同；不能从事件数推断流量或时间。 |
| softmax / 概率 | `attention_probs` 有 128 条 Softmax、128 条 flat_from_vtcm、2 条 Concat；两条 Concat 输出分别是 `1×8×512×512` 和 `1×6×512×512` 的 QUInt16。 | `qk`、`score`、`probability` 会话缓冲各申请 `14×64×512×2 = 917,504 B`；候选 softmax 直接构造 AV panel。 | QNN trace 暴露整片图张量，fixed 使用 64 行容量的会话缓冲；QNN 形状不证明这两块始终同时实际驻留。 |
| AV | `av` 有 28 条 `q::ConvLayer_s1.opt`、8 条 SlicePad 和 8 条 flat_to_vtcm；后者输出为 `1×1×512×512` QUInt16。 | 每 tile、每 head 对可见 V 打包并执行 AV；低、高两概率平面显式写 VTCM，结果读回并产码。 | 同为 HMX 路线，但布局、生命周期和处理粒度不同；尚无等价硬件流量计数。 |
| O 与 FFN | O 有 4 条、gate 和 up 各 19 条、down 有 84 条 `q::ConvLayer_s1.opt`；`silu_product` 有 114 条 mul 及 1,152 条 DramToTcm。 | O 每 64 行执行；4 个 tile 的 RMS2 结果累积后，对 256 行做 gate、up、SwiGLU 和 down。 | FFN 合组与 QNN 图切片不同；QNN 的节点与事件数量不能直接映射为 fixed 的次数或字节。 |

上述 QNN 输出形状是 graph/op instance 暴露的逻辑形状，不等于物理 HMX
micro-tile。fixed 的完整计算仍包含偏置、RoPE、残差、RMS 及提交；
表格未把它们视为不存在。

## 与五个峰值的对应

同一原始 optrace 对每个 counter 求最大记录，列出**第一次**出现最大值时所有
正持续时间节点事件；区间按 `[start, end)` 判断：

| counter | 记录数 | 最大记录 B | 首次峰值时并发节点／事件 |
| --- | ---: | ---: | --- |
| VTCM alloc | 11,212 | 3,932,160 | `attention_probs` Concat、`av` DMA wait 和 ForceFormat |
| VTCM read | 10,412 | 3,768,320 | `v_expand_converted_UFIXED_POINT_8` 的 4 条 SlicePad 和 1 条 TcmToDram |
| VTCM write | 10,412 | 3,145,728 | `attention_probs` 的 flat_to_vtcm |
| DRAM read | 10,412 | 16,777,216 | `av` 的 4 条 SlicePad，以及 `q_rope_cos` SyncOp |
| DRAM write | 10,412 | 4,194,304 | `attention_probs` Concat、`k_rope_sin` DramToTcm、`q_heads` DMA wait |

两处数值与概率图张量大小一致：`6×512×512×2 = 3,145,728 B`，
`8×512×512×2 = 4,194,304 B`。前者的首次峰值与输出为
`1×6×512×512` 的 flat_to_vtcm 起点重合；后者与 Concat 起点重合，
但同一时刻还有其他节点。这是**尺寸与时间吻合**，不是已证明的 counter
归因或物理实际搬运字节。其他三项峰值也不能仅凭并发节点确定来源。

fixed 的 917,504 B 是一个普通堆缓冲的申请大小；QNN 这两个值分别是
counter 最大记录。二者统计口径不同，不能相减得到节省量。fixed 的
QK 和 AV 各自显式权重写 VTCM 推导均为 `2,064,384 B`；这是候选整次
T512 的**部分逻辑写入总量**，不能与 QNN 的单条最大记录比较。

## 已验证与下一步

已核对原始 QNN 归档及 fixed 设备归档的 manifest SHA、fixed 两个关键源码哈希；
上轮两轮采集的 72 张最终输出与绑定的独立 CPU 参考逐字节一致。此次重新解析
trace 并验证事件去重及半开区间归属；没有新增逐节点真机计数或 QNN 中间码。

目前最明确的差异发生在 **QK 后的布局转换、概率物化与 AV 交接**。其对实际
总线流量和耗时的贡献仍未知；不能把结构差异说成性能根因。下一步应在同一
fixed 构建中以显式诊断开关记录每 tile 的 QK、scale/mask、softmax、AV 起止
qtimer，以及按实际执行路径累计的显式写入／读回；再同步 SysMon，并验证埋点
前后最终输出和失败不提交。SysMon 仍是系统级采样，QNN counter 定义未确认前
也不能声称逐项同口径。

后续 fixed 真机分段采集与复验见
[阶段内存观测](t512-memory-stage-capture-20261217.md)。

## 复算

先按 [fixed 内存报告](t512-memory-observation-20261217.md) 校验并复算
fixed 设备归档。以下命令校验 QNN optrace SHA 后输出节点事件、输出形状和
五项峰值处的全部并发事件；输出重定向时必须使用不存在的新文件。

```bash
python3 tools/fixed/analyze_t512_qnn_memory.py \
  /home/maxin/Code/QNN/QCS8550_evidence/qnn-t512-optrace-20261211/optrace.json
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests \
  python3 -m unittest fixed.unit.test_analyze_t512_qnn_memory
```
