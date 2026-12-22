# 案例记录：2026-12-15 QCS8550 / QNN HTP

本页是有日期和身份边界的案例，不是未来 SDK 或其它 workload 的保证。使用前先确认当前 profile 的 SDK、context、输入和设备与下列证据一致。

## 已绑定事实

- 12 月 15 日 P1 B1/B2 与三轮官方 QNN optrace 记录同一组 runtime/skel hashes；本机 SDK 样本逐项匹配。HTP v73 skel SHA-256 为 `68664240ce331750b0841d62afbb21ff8db6ca723b9c23f3dad894078b481c27`。
- optrace 中七个主要投影均有 HMX `q::ConvLayer_s1.opt` 实例。L=1 的输出通道切片是 HTP op 形状，不代表 HMX 硬件 micro-tile。
- stripped skel 的 `.text` 有 4 处对 `hmx_v73_convhbh1x1_stride1` 的直接调用；函数入口 `0x004dea40`、大小 `0x254`。它与投影 HMX op 的 dtype/kernel family 相符，但无法证明具体 graph node 走了哪个 callsite；仍有 19 行 HMX 指令显示 `<unknown>`，ABI/内部算法未恢复。
- 长 KV QK、masked-QK、AV 图节点是混合执行。QK/AV 有 HMX `ConvLayer_s1.opt`，但 optrace 的 HTP instance cycles 主要归属 HVX 子操作，不能把“用了 HMX”理解为 HMX 主导。
- `v_expand_converted_UFIXED_POINT_8` 的 HTP 子操作包括 HVX `SlicePad_shape_inplace`、`Concat`、`linearclip` 和 `flat_to_vtcm`；`linearclip` 输出 QUInt8，说明被观测到的 KV 路径包含 QUInt16 中间数据整理/转换为 QUInt8 分块。

## 长 KV profile 的数字与限定

- c4096 stateful L=3968 三轮 accelerator-cycle 中位数：21.355 M cycles；KV 扩展/拼接占比中位数 49.75%，注意力算子组 43.91%。
- `v_expand_converted_UFIXED_POINT_8` 为 7.97–10.67 M cycles；profile viewer 报告 HMX resource 25.3–26.7%、四条 HVX thread 的单线程范围 54.5–76.8%。
- HTP 子操作实例的 resource-flag cycle 聚合显示：QK HMX 0.167–0.177 M、HVX 4.25–4.34 M；AV HMX 0.026–0.028 M、HVX 1.43–1.45 M；masked-QK 2.66–2.68 M HVX 且没有 HMX 实例；V 转换的 HVX 实例 7.63–10.33 M。
- Profile 用 custom burst vote、DCVS off，clocks 未锁。viewer ratio 和 HTP 子操作 cycles 不是 SysMon system-level utilization 或资源 busy time；resource-flag cycles 不能相加当硬件时间。

## P2 长 KV 完整调用续测

- P2 是 L=3968→4096 的 128 步 stateful sequence。hidden SHA 完全相同；QNN 与 fixed 的初始 K/V 按 layout 重排后各 507,904 个 code 零 mismatch。
- 12 月 15 日同一设备采集：官方 QNN P2 P50 0.814186 s，当前 fixed P50 2.371522 s；观察比值 2.913×，每步均为完整调用间隔。
- 这不是归一化 A/B：QNN 用 custom burst、DCVS off、core/bus MAX；fixed 用 `regression_default` 且无匹配 vote；采集顺序 QNN 在前、fixed 在后，没有长场景 A-B-A-B，clocks 未锁。相同 QNN binary/context/input 的 12 月 6 日 P2 P50 为 0.923138 s，进一步说明跨次运行波动不可忽略。
- 当前 fixed attribution 中 `ATTENTION` 占主阶段 qtimer ticks 约 74.6%；四 worker 的 QK 累计值最大，其后是 scale/mask 和 softmax。worker 累计 ticks 是嵌套并行诊断值，不是 wall time，且不可与 QNN accelerator cycles 直接比较。
- 下一候选是显式 decode QK 实验，保持 cache、mask/softmax/AV 不动；先过数值与失败语义，再在统一 power vote 下交替测完整 P2。不能据此把默认实现切到 HMX。

详细数值、哈希和原始输出链接见[证据报告](../../../../docs/common/evidence/qnn-aligned-fixed-p1-rerun-20261215.md)。

## Dynamic 对照的边界

- Dynamic `T1-L3968` profile 有 rep0–5；`src/dynamic/host/profile.c` 明确 rep0 为 warm-up。rep1–5 `host_ns` 完整调用 P50 为 7.162 ms，range 6.711–7.504 ms；QK 归属段 P50 55,327 QTimer ticks，即 2.882 ms（19.2 MHz）。
- 该场景 visible history ≥64 时将 split attention worker wall 归到 QK，softmax/AV 为 0 是计时归属，不代表未执行。
- Dynamic `host_ns` 与 QNN accelerator cycles/profile viewer 不是相同计时 domain；L=3968 输入也未在该比较中证明逐字节一致。因此不得从这些值推导谁快、快多少。
- 本次发现只支持下一步测量 Dynamic attention 长 KV 的阶段成本，并把 QNN QUInt8 KV 转换作为待验证候选；不代表应该直接复制转换、不代表官方 QNN 全量复刻已完成。

完整 runtime/device identity、optrace 表、图周期、profile raw files、A/B 结果和历史 Fixed HMX 实验见：

- [QNN HTP profile 与 skel 报告](../../../../docs/common/evidence/qnn-aligned-fixed-p1-rerun-20261215.md)
- [Dynamic/QNN P1 A-B-A-B 报告](../../../../docs/common/evidence/p1-dynamic-qnn-ab-rerun-20261215.md)

## 未来复用时的提醒

当前仓库 fixed HMX projection 实验在该 decode microkernel 上约慢于 HVX 4.51 倍；这只描述本次形状、实现、设备条件，不可外推到官方 QNN 的 HMX kernel。官方 QNN 的数值语义、硬件映射和 performance reproduction 是三个独立验收项。

## 2026-12-16 的推进与口径修正

本页的 12-15 数字与身份未被修改。12-16 的后续工作把证据推进到以下层级，引用本页数字前先读对应报告：

- [K5 optrace 复算](../../../../docs/common/evidence/qnn-c4096-k5-optrace-review-20261216.md)：把长 KV 的 HMX/HVX 参与从“资源事件总数”推进到 K5 graph-node 级，并修正事件计数与标签命中口径。本页“HTP 子操作实例的 resource-flag cycle 聚合”与 K5 报告的“profile graph-node cycles”是两种不同口径，不能相加、换算或直接比较。
- 12-16 A1/A2 的 `identity.txt` 记录的 `libQnnHtpV73Skel.so` SHA-256 与本页相同（`68664240ce331750b0841d62afbb21ff8db6ca723b9c23f3dad894078b481c27`）。
- 12-16/12-17 的 P2 候选报告与归档对应见 [evidence-index-2026-12-16.md](evidence-index-2026-12-16.md)。
