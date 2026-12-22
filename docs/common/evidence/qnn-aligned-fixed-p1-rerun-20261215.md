# QNN-aligned fixed route 的 P1 复刻验证

日期：2026-12-15。设备：QCS8550 / SM8550，CDSP，Hexagon v73。对象是仓库已有的
`qnn_aligned_fixed_a16_v1` 路线，不是 Qualcomm QNN runtime。

## 结论

- **数值语义复刻通过。** 使用 manifest 登记的 QNN formal archive 作 reference，固定路线 short、long 的数值验收和六次重复一致性均 PASS。
- **性能/硬件执行映射未复刻。** 同一 P1 short 512-step 场景下，fixed route formal P50 为 **3.931418 s**；本轮官方 QNN HTP A/B 的合并 P50 为 **1.904111 s**，fixed route 约慢 **2.065 倍**。官方 QNN 本轮仍标为 `UNQUALIFIED`，两者时钟未锁定，也不是相同的性能 profile，故此差值仅作观测，不能作为已归一化的性能结论。
- 当前 fixed DSP 构建走固定编码的自有 HVX 实现；构建未启用 HMX。它复刻的是 QNN block 的固定量化/数值语义，不是 QNN 的 proprietary kernel、HVX/HMX 分配或执行调度。因此还不能据此判断 dynamic 相对官方 QNN 慢在哪一段。

## 本轮正式结果

| 场景 | workload | formal P50 | 最小–最大 | 数值/重复验收 |
| --- | --- | ---: | ---: | --- |
| short | KV 0→512，512 个单 token step | 3.931418 s | 3.853631–3.964254 s | PASS；5 个 formal repetition，逐重复结果一致 |
| long | KV 3968→4096，128 个单 token step | 2.475289 s | 2.371618–2.756172 s | PASS；5 个 formal repetition，逐重复结果一致 |

每场景另有 1 次 warmup。所有 step 的 transport/status/`ok` 检查均成功。数值判定使用已登记的
`qnn-0.3c-formal-d2.tar.gz`（SHA-256：
`fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`），不是拿本轮未登记的外部输出作 reference。
验收器还将 `inputs` 判为 manifest match。QNN target 的性能项仍为 `TARGET_PENDING`，因为
`qnn_target.json` 尚无冻结的性能 gap；这不影响上述数值验收 PASS。

## 与官方 QNN P1 的边界

官方 QNN P1 使用 QNN HTP runtime 执行冻结 stateful graph；本轮测得 1.904111 s，详见
[Dynamic/QNN A-B-A-B 报告](./p1-dynamic-qnn-ab-rerun-20261215.md)。本 fixed route 运行相同的
short 0→512 场景和 hidden 输入，但用仓库自己的 fixed host/DSP 实现。其构建 route 为
`qnn_aligned_fixed_a16_v1`，performance profile 为 `regression_default`；SysMon/debugfs 没有与本次 fixed
formal 同步采集，不能把前一轮 Dynamic/QNN 的时钟与利用率数字套用到这里。

本报告归档的 fixed P1 运行使用 fixed route 与 `FIXED_THREADS`，其投影走 HVX。后续新增的显式实验开关
`-DDECODER_BLOCK_FIXED_HMX_PROJ` 将七个 decode 投影交给 fixed HMX 后端；默认构建不变，且该开关不能与
`-DDECODER_BLOCK_FIXED_T512` 同时使用。设备试验结果见下节，当前实现没有达到 QNN 性能。

## Fixed decode HMX 实验（2026-12-15）

该实验复用 `fixed_prefill_hmx` 的 HexKL 微内核，不是 QNN proprietary kernel 的复刻。HexKL 文档定义的
`hexkl_micro_hmx_mm_u8i8` 固定计算 64×32 activation tile 乘 32×32 weight tile；decode 每次只有一行输入，
因此实际只打包并合并活动行；硬件仍计算 tile 中其余行，但这些输出被丢弃。整个 block 只锁定一次 HMX。

在 QCS8550、transport 1 上，使用相同的 fixed weights、c512 profile 和 `hidden_short.f32` 做六轮 HMX/HVX
profile formal。输入哈希一致；六轮的 `hidden_out`、K、V 文件均逐字节一致。fixed formal 生成 rep0–5，
汇总按约定丢弃 rep0 warmup，以下 P50 和范围由 rep1–5 的 512 次 RPC 时长求和：

| 路线 | 512-step P50 | 最小–最大 |
| --- | ---: | ---: |
| HVX profile | 4.071644 s | 3.933641–4.100108 s |
| HMX decode profile | 18.381592 s | 18.200300–18.445054 s |

该 HMX 路线约慢 **4.51 倍**。profile 中每次调用 `PROJECT` 的 qtimer ticks P50 为 HVX **58,071**、HMX
**495,938**（约 **8.54 倍**）；其占顶层阶段 ticks 的 P50 分别为 **49.6%** 和 **74.8%**。这不是
硬件 utilization，也不是 QNN 算子周期。设备时钟未锁定，结果是配对诊断而非最终性能资格判定。

对 manifest 已登记的 P03c HTP v73 skel 样本（SHA-256：
`68664240ce331750b0841d62afbb21ff8db6ca723b9c23f3dad894078b481c27`）重新核对身份后，确认它不是与本轮无关的旧
样本：12 月 15 日 QNN P1 的 B1/B2 capture identity 和官方 optrace 三轮 identity 均记录同一组 QNN SDK 文件哈希，
本机对应文件逐项匹配。关键身份为 `libQnnHtp.so` `ab2c47da90072d3b18c904f5ade34efce32ef27dbee01941e3a9dd17223d76f5`、
`libQnnSystem.so` `ec3f3c61e04754645ae2d2d4f97981dfd29d4c91a1b82d3fb4ca40c2c9ab4c37`、
`libQnnHtpV73Stub.so` `97c80e62cfe6e10b24860a5a41f3d271cb131b419cee3bf2f8864ed8471109d5`、
`libQnnHtpNetRunExtensions.so` `ff0df91a395902fddefbfc3760d704ad2bce0b9acea954f0ea6dbe41b7fa6cfb`、
`libQnnHtpV73Skel.so` `68664240ce331750b0841d62afbb21ff8db6ca723b9c23f3dad894078b481c27` 和 `qnn-net-run`
`bae7c5555ade2f957c98292bd750c9a7501c933c453f15ae8bc7a22c43fd5d34`；graph identity 为
`2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015`。

此 stripped Hexagon DSP ELF 没有公开的 dense/matmul/fully-connected 入口，但其 `.text` 全段反汇编确实找到
4 处直接调用 `hmx_v73_convhbh1x1_stride1`（入口 `0x004dea40`，大小 `0x254`）。该函数名指向 HMX v73 的
H-B-H 1x1 convolution 变体，与 optrace 中 QInt8 权重、QUInt16 激活/输出的 HMX `ConvLayer_s1` 路径相符；
这是相互支持的执行映射证据，不等于已经证明某个 graph node 实际走过这 4 个 call site。调用方没有可用的
符号名；定点反汇编中该 kernel 循环仍有 19 行指令显示为 `<unknown>`，因此无法恢复核心 HMX 指令和完整 ABI，
也不能把这些 call site 精确归属到具体 QNN graph node。

完整设备输出、profile、输入哈希、设备信息及 build identity 已打包到
[HMX/HVX profile 诊断归档](../../../build/fixed-hmx-vs-hvx-profile-formal-20261215.tar.gz)，SHA-256：
`6fc3ba697dc63ddb830421921067597a1a592d44c76c4e1c686bd5515941338e`，并登记在
[manifest.sha256](../../../artifacts/manifest.sha256)。fake-HMX 算术回归、真实 HMX simulator 单行回归和
fixed route HMX 构建均通过。现有 64×32 微内核在单 token decode 上仍明显低效，因此不能把这条实验路线
晋级为默认，也不能据此宣称性能复刻 QNN。

## 官方 QNN 单算子 profile：D2 历史执行周期

使用官方 `qnn-net-run` 的 `detailed + optrace` 数据复核 QNN 图内的执行周期。数据来自 2026-12-07
D2/K5 单次调用；QNN SDK 为 `v2.34.0.250424201103_119471`。上下文分别是 L0、L=1、L=3968。
profile 中的 `Accelerator (execute) time (cycles)` 为完整 accelerator 执行周期；下表按 profile
里的算子周期求和分组，不能当作墙钟时间占比或硬件 utilization。以下 12 月 15 日重复采样显示周期会
有明显波动，因此本节仅保留为历史诊断，不再把单次百分比当作稳定基线。

| QNN 上下文 | 总周期 | 投影 Q/K/V/O/gate/up/down | 注意力 QK/mask/softmax/AV | KV 拼接/扩展 | 其他算子 |
| --- | ---: | ---: | ---: | ---: | ---: |
| c512 L0 | 1,420,645 | 853,353 (60.07%) | 235,767 (16.60%) | 13,247 (0.93%) | 318,278 (22.40%) |
| c512 stateful L=1 | 1,960,926 | 288,998 (14.74%) | 1,139,984 (58.13%) | 264,684 (13.50%) | 267,260 (13.63%) |
| c4096 stateful L=3968 | 25,086,206 | 748,839 (2.99%) | 9,513,738 (37.92%) | 14,295,885 (56.99%) | 527,744 (2.10%) |

最重算子也随场景变化：L0 主要是 up/gate/down（258,484/258,408/257,134 cycles）；L=1 的
qk/masked_qk/av 为 487,695/349,247/243,459 cycles；L=3968 的
v_expand_converted_UFIXED_POINT_8/qk/masked_qk/v_expand 为
10,604,242/4,794,144/2,695,614/2,516,721 cycles。
这说明长历史场景的诊断重点应覆盖 KV 拼接/扩展和注意力，而不能只复刻 HMX dense projections。

optrace 的资源标记也不是“一类算子只跑一个单元”：K5 汇总中七个投影均有 `uses_hmx` 事件
（Q/K/V/O/gate/up/down 分别为 4/1/1/4/19/19/4 个事件）；L=1 的 qk 事件组同时含 HMX 与 HVX
标记，av 事件组含 HMX、HVX 和 DMA 标记。事件数不是 cycles，也不是 utilization；K5 对 QK、AV、
KV 算子只作记录，不把这些标记当作执行映射验收。因此不能把注意力或 KV 扩展简单断言为纯 HVX。

这些历史 profile 的 context SHA 与 P1 正式采集使用的 QNN context 一致，但 K5 输入只代表各场景的一次
诊断调用；当时没有 c512 L=256 profile，也不是 12 月 15 日 P1 序列的逐步 optrace。它们能定位热点类别，
不能直接用来换算 P1 墙钟差距。12 月 15 日已补采 L0/L1/L256/L3968 的重复 profile，见下节；完整调用
wall P50 仍须独立对齐比较。

证据文件位于 sibling QNN 项目： [c512 L0 profile](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/formal-d2/k5/c512_l0/attempt1/profile.csv)、
 [c512 L=1 profile](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/formal-d2/k5/c512_stateful/attempt1/profile.csv)、
 [c4096 L=3968 profile](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/formal-d2/k5/c4096_stateful/attempt1/profile.csv)
及 [c512 stateful K5 optrace 摘要](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/formal-d2/k5/c512_stateful/k5.tsv)。
context、原始 profile log、CSV、optrace JSON 与 K5 摘要的 SHA-256 已登记在
`artifacts/manifest.sha256` 的 `qnn-evidence/qnn-profile-d2-*` 项下。

## 12 月 15 日官方 QNN 重复 optrace

使用同一 SDK、设备固件、context 和冻结输入，按官方 K5 流程分别启动三个独立 `qnn-net-run` 单次
profile。新增 L=256 输入由冻结的 P1 hidden 与 QNN reference KV 历史生成；生成器在 L=1 的六个输入
字节级匹配原冻结 K5 输入。每个 profile 的 operator sub-event cycles 之和都等于
`Accelerator (execute) time (cycles)`。下表给出三次独立采样的中位数和范围；分类口径与上表一致。

| 场景 | 总周期中位数 [范围] | 投影占比中位数 [范围] | 注意力占比中位数 [范围] | KV 拼接/扩展占比中位数 [范围] |
| --- | ---: | ---: | ---: | ---: |
| c512 L0 | 749,956 [731,566–756,404] | 31.63% [31.17–31.80] | 31.97% [31.39–32.06] | 1.73% [1.66–1.75] |
| c512 stateful L=1 | 1,904,310 [1,856,164–2,349,595] | 13.80% [11.90–23.17] | 59.20% [49.03–61.40] | 13.65% [11.38–14.12] |
| c512 stateful L=256 | 2,726,771 [1,937,754–2,767,480] | 27.55% [13.32–28.26] | 43.83% [43.75–59.64] | 10.28% [10.17–13.57] |
| c4096 stateful L=3968 | 21,354,682 [21,339,660–25,082,675] | 3.57% [3.15–3.61] | 43.91% [38.03–44.22] | 49.75% [49.56–56.03] |

输入和 context hash 在三轮间相同，但 L=1、L=256 和 L=3968 的总周期范围分别约为中位数的
25.9%、30.4% 和 17.5%；本轮没有锁定 DSP 时钟。尤其 L=1/L=256 的投影占比变化较大，不能选择
单次采样做结论。稳定可见的方向是：L=3968 的 KV 扩展和注意力算子组占据主要周期；这仍是算子组
周期归因，不是 HMX/HVX utilization，也不能直接解释 Dynamic 与 QNN 的墙钟差距。

新 optrace 再次确认七个投影都有 HMX 标记。QK/AV/KV 则是混合执行：L=256 的 qk 事件组含 42 个
`uses_hmx`、350 个 `uses_hvx` 事件，av 含 14 个 HMX、126 个 HVX、14 个 DMA 事件；L=3968 的
qk 含 238 个 HMX、2,038 个 HVX、56 个 DMA 事件，k_expand 含 25 个 HVX 和 22 个 DMA 事件。
这些是 optrace event 行数，不是周期或利用率。它们能说明图中出现了哪些资源标记，但不能证明本仓库的
实现正确复现了对应子路径；本仓库 fixed HMX 回归只验证七个投影，尚未验证 QNN 注意力中的混合 HMX/HVX
子路径。因此不能把注意力或 KV 扩展简单断言为纯 HVX，也不能把资源标记当作执行映射验收。

进一步读取同一 optrace 的 HTP Op Instances 表后，能把 graph node、HTP kernel 类型和 HMX/HVX 标志对应起来。
在 c512 stateful L=1 的单步 profile 中，七个投影均由 `q::ConvLayer_s1.opt` 的 HMX 实例执行；输出按通道切片：
Q/O/down 各为 3 个 256 通道加 1 个 128 通道实例，K/V 各 1 个 128 通道实例，gate/up 各 19 个 256 通道实例。
这描述的是 HTP op 的输出分块，不代表 HMX 硬件微 tile 尺寸。QK 和 AV 同时出现 HMX/HVX 实例，但按实例周期看
主要工作落在 HVX。

c4096 stateful L=3968 的三轮 optrace 进一步显示，`v_expand_converted_UFIXED_POINT_8` 是主要周期项之一：
7.97–10.67 M cycles，占 accelerator cycles 的 29.5–33.1%；QK、masked-QK、AV 也以 HVX 实例为主。该场景的
HTP Resources 表报告 HMX 资源利用率 25.3–26.7%，四个 HVX thread 的单线程利用率范围为 54.5–76.8%。
这是 QNN profile viewer 按该次 graph 时间窗统计的资源周期比例，不是 SysMon 系统级利用率，也不是跨
capture 的稳定硬件常数。三轮 profile 使用 custom burst vote、DCVS off，且 clocks 未锁；它适合识别
执行映射和优化目标，不能替代无 client vote 的 P1 完整调用性能数据。长 KV 的首要待验证方向是 HVX KV
扩展/转换与 QK/AV 数据流，而不是继续假设所有注意力都由 HMX 执行。

HTP Op Instances 进一步显示，`v_expand_converted_UFIXED_POINT_8` 的主要子操作是 HVX
`SlicePad_shape_inplace`、`Concat`、`linearclip` 和 `flat_to_vtcm`；其中 `linearclip` 输出为 QUInt8，
代表路径将 QUInt16 KV 中间数据整理并转换为 QUInt8 分块。QK/AV 也有 HMX `ConvLayer_s1.opt` 实例，
但 HTP 周期同时包含大量 HVX 的权重重排、scale 转换、slice/concat 等操作；所以“图中有 HMX kernel”
不等于该图节点主要由 HMX 周期支配。三轮中，QK 的 HMX 实例周期和 HVX 实例周期分别为
0.167–0.177 M 与 4.25–4.34 M；AV 分别为 0.026–0.028 M 与 1.43–1.45 M；masked-QK 有
2.66–2.68 M HVX 实例周期，没有 HMX 实例。`v_expand_converted_UFIXED_POINT_8` 的 HVX 实例周期为
7.63–10.33 M。这里是 HTP 子操作报告周期按资源标记的汇总，不是硬件资源 busy time 或 utilization，
也不应用这些数值推导系统级占比。

本轮 profile 均为单步诊断调用，没有采集完整 P1/P2 序列时长；profile 批次的设备身份记录 clocks
未锁定。证据包 [qnn-official-profile-rerun-20261215.tar.gz](../../../build/qnn-official-profile-rerun-20261215.tar.gz)
包含三轮输出和 L=256 输入；SHA-256 已登记在 `artifacts/manifest.sha256`。代表性原始结果：
[L=256 profile.csv](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/profile-rerun-20261215-r2/k5/c512_l256/attempt1/profile.csv)、
[L=3968 profile.csv](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/profile-rerun-20261215-r2/k5/c4096_stateful/attempt1/profile.csv)、
[L=256 输入身份](../../../build/qnn-profile-inputs-20261215/k5/c512_l256/input_identity.txt)。

## Fixed 与 Dynamic 的分段诊断

为定位自有实现的差异，另采集了 attribution build。Fixed profile 覆盖 short formal 的完整 512 步；
Dynamic 使用现有 `run_profile.py` 的 `T1-L0`、`T1-L256` 代表点，两者使用同一份 hidden 输入。
表中的 stage sum 是对应调用各自互斥 DSP segment ticks 的总和，按 19.2 MHz QTimer 换算。它是
**Fixed 与 Dynamic 自有实现之间的诊断**，不是官方 QNN 的 per-op profile，也不是正式序列 wall P50。

| KV 长度 | Fixed stage sum P50 | Dynamic stage sum P50 | Fixed runner wall P50 | Dynamic runner wall P50 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4.957 ms | 2.808 ms | 5.989 ms | 3.869 ms |
| 256 | 6.125 ms | 2.945 ms | 8.015 ms | 4.483 ms |

Fixed 的粗粒度 segment 包含 `PREP/PROJECT/BIAS_ROPE/ATTENTION/MIDDLE/SWIGLU/COMMIT`；Dynamic
细分为 QKV prepare/linear、attention、O、FFN prepare、gate/up、SwiGLU、down 等段，分段边界不完全
相同，不能逐列直接相减。Dynamic 在 visible history ≥64 时将 split attention 的工作墙钟记在 `QK`
段，因此该 profile 中 `SOFTMAX`、`AV` 为 0 是计时归属方式，不表示没有执行这些操作。Fixed worker
子段是嵌套诊断值，不得再加到 ATTENTION 上。两个 profile build 的时钟未锁定，且 Dynamic 代表点
不是连续跑完 512 步；以上只用于确定后续应测的阶段。

### L=3968 单步诊断：只对照执行映射，不对比耗时

Dynamic 的 `T1-L3968` attribution 有 rep 0–5；[profile.c](../../../src/dynamic/host/profile.c) 明确 rep 0
为 warm-up，因此只用 rep 1–5 计算统计。`host_ns` 完整调用 P50 为 7.162 ms，范围 6.711–7.504 ms；
`qk` stage P50 为 55,327 QTimer ticks，按 19.2 MHz 换算为 2.882 ms。visible history 达到 64 后，
Dynamic 把 split attention 的 worker wall 归到 `qk`，因此 `softmax`、`av` stage 为 0 是计时归属，
不是没有执行。

QNN 对应的 c4096 stateful L=3968 profile 报告 accelerator cycles 中位数 21.355 M，KV 扩展/拼接占
49.75%，注意力算子组占 43.91%；optrace 还显示其中 V 的 QUInt16→QUInt8 布局/转换路径主要由 HVX
执行。Dynamic `host_ns` 是完整调用墙钟，QNN 数据是带 custom burst vote、DCVS off 的单步 graph
accelerator-cycle profile；两边时钟与采样口径不同，且没有在此证明 L=3968 输入逐字节相同，不能用
这些数值判定哪一方更快或换算性能差距。当前能得出的工程方向仅是：单独测量 Dynamic 长 KV attention
各阶段，并把 QNN 的 KV 转换/布局作为待验证候选，而不是直接照搬 QUInt8 路径或改变默认实现。

## P2 128 步长 KV 对照与 Fixed 分段（2026-12-15）

### 输入与身份

官方 QNN formal runner 完成了 K5、P1/P2 stateful、静态 control 和 original-L0 单元。P2 为
L=3968→4096 的 128 个单 token 调用；stateful sequence 有 1 次 warm-up 和 5 次正式重复，K4 通过。
本轮 P1 sequence 的 K3-D 在 9 个位置超限并被标为 `NUMERIC_REJECTED`，但 P2 没有 K3-D 超限记录；
因此这里只报告 P2，不把整轮称为数值全通过。

- QNN `hidden_P2.f32` 与固定路线 `hidden_long.f32` 的 SHA-256 均为
  `cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688`。
- QNN 初始 K/V 与固定路线前缀采用不同 layout；按 `[head, dim, capacity]` / `[head, capacity, dim]`
  到 `[position, head, dim]` 重排后，K、V 各 507,904 个有效 code 均为 0 mismatch。固定路线设备输入
  哈希与 [manifest.sha256](../../../artifacts/manifest.sha256) 登记值一致。
- QNN HTP v73 skel SHA-256 为 `68664240ce331750b0841d62afbb21ff8db6ca723b9c23f3dad894078b481c27`；
  formal graph identity 为 `2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015`。
  两次设备采集的 product/fingerprint 均为 kalama / `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`。

### 完整调用时长

下表均为 128 个完整单步调用间隔之和，丢弃 rep0 warm-up 后取 5 个 formal samples 的 P50：

| 路线 | P2 P50 | 最小–最大 | 每步平均 | 频率/投票条件 |
| --- | ---: | ---: | ---: | --- |
| 官方 QNN | 0.814186 s | 0.802364–0.826170 s | 6.361 ms | custom burst，DCVS off，core/bus MAX；clocks 未锁 |
| 当前 fixed，无 profile | 2.371522 s | 2.360415–2.391049 s | 18.528 ms | `regression_default`，runner 未施加对应的显式 HTP vote |

本轮观测比值为 fixed/QNN **2.913×**，但不是归一化的性能结论：QNN 使用 MAX custom-burst，fixed 使用默认
profile；QNN formal suite 先运行，fixed 随后运行，没有对长场景做 A-B-A-B 交替，HTP clocks 也未锁定。
同一 QNN binary/context/input 的 12 月 6 日 P2 formal P50 是 0.923138 s，较本轮慢约 11.8%，说明
跨次运行环境足以影响绝对时长。此前 fixed `2.475289 s` 的正式结果也只作历史记录：其 build source
hash 与当前 `fixed_block.c`、`fixed_project.c/.h`、`build.sh` 不同，不能代表当前源码。

当前 QNN formal 原始目录保存在 sibling project 的 `build/` 下，identity 与逐输出 `outputs.sha256` 均在
归档目录中；本轮尚未进入 manifest-registered QNN evidence archive，因此这些新时长仍为 ADVISORY。

### Fixed P2 阶段归因

当前源码另以 `DECODER_BLOCK_PROFILE` 构建并采集同一 P2 输入；profile 与无 profile 两个 build 的六轮
`hidden_out/K/V` 输出逐字节一致。以下是 rep1–5 每轮累加 128 步后的 qtimer ticks 中位数；主阶段
`ATTENTION` 占主阶段 ticks 总和约 74.6%：

| 主阶段 | qtimer ticks P50 | 主阶段占比 |
| --- | ---: | ---: |
| PREP | 1.143 M | 2.7% |
| PROJECT | 6.163 M | 14.6% |
| BIAS_ROPE | 1.599 M | 3.8% |
| ATTENTION | 31.369 M | 74.6% |
| MIDDLE | 1.016 M | 2.4% |
| SWIGLU | 0.653 M | 1.6% |
| COMMIT | 0.131 M | 0.3% |
| 主阶段合计 | 42.074 M | 100% |

Attention worker 的嵌套累计 ticks 为 QK 50.279 M、scale/mask 32.419 M、softmax 29.104 M、AV 3.679 M。
这些值是四个 worker 的累计计时，worker 彼此并行且嵌套在 `ATTENTION` 内，不能加到主阶段或当作 wall time。
它们只说明当前 fixed 长 KV 的 QK 与 scale/mask/softmax 是值得继续拆分的成本，不可与 QNN accelerator
cycles 直接比较。

与 manifest-verified 的历史 QNN D2 P2 输出做 report-only code comparison 时，当前 fixed 五次输出彼此一致：
`hidden_out` 的 median row relative-L2 为 `4.2949e-4`（max `1.5394e-3`，最大 code 差 14）；
K 为 `5.2845e-5`（max `9.0827e-5`，最大 code 差 2）；V 为 `5.3194e-5`（max `1.9568e-4`，
最大 code 差 2）。这是 [compare_qnn_outputs.py](../../../tools/fixed/compare_qnn_outputs.py) 的报告型
比较，不是 acceptance gate，也不代表模型质量结论。

随后已增加可回退的 fixed burst 投票构建，并完成同投票条件下的 P2 交替采样，结果见下节。性能差距仍然存在；
当前证据不支持直接把默认 attention 改成 HMX，也不支持把差距归因到单一 kernel。下一步应围绕完整调用的
长 KV attention 热点提出并验证候选，保持 KV cache、mask/softmax/AV 与其他阶段不变。

## P2 同投票条件交替采样（2026-12-15）

### 实验配置与顺序

新增显式构建开关 `DECODER_BLOCK_FIXED_PERF_BURST`，默认 fixed 构建不变。该实验版在 session 打开时设置
DCVS disabled、core/bus MAX、sleep latency 40 µs，并在 host 端对 FastRPC handle 设置 `RPC_PM_QOS`、
100 µs latency；没有开启 RPC polling。关闭 session 时重置 HAP DCVS v3 请求并销毁 power client。
构建身份将此 profile 标记为 `qnn_burst_vote`。
复现构建命令（目标目录必须是尚不存在的新目录）：

```bash
bash scripts/build.sh build/fixed-p2-burst-vote-repro \
  -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_PERF_BURST
```

P2 使用同一设备、manifest 中登记的 fixed weights/constants/KV 前缀、同一 hidden 序列和同一官方 QNN
binary/context/input。顺序为 **fixed burst → QNN burst → fixed burst → QNN burst**；每段 1 次 warm-up、
5 次正式序列，每个正式序列累加 L=3968→4096 的 128 次完整单 token 调用。QNN burst identity 记录
`rpc_polling not configured`，fixed host 的 `remote_handle64_control` 返回成功。HAP 的固定参数与 QNN
公开的 burst 参数对齐；QNN 内部是否使用完全相同的 FastRPC latency flag 仍未从其二进制实现独立确认，
因此这里称为参数对齐实验，不宣称底层实现完全相同。

### 结果

P50 取两段、共 10 个正式序列的完整调用 wall-time 总和：

| 路线 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: |
| 官方 QNN burst | 0.812076 s | 0.799778–0.823422 s | 6.344 ms |
| fixed burst vote | 2.225038 s | 2.212807–2.256474 s | 17.383 ms |

fixed/QNN 为 **2.740×**。仅补齐公开的 burst 频率/延迟参数没有复刻 QNN 性能；剩余差距可能来自 kernel
实现、runtime 对投票的具体映射或两者组合。对照此前 fixed default 的 ABBA P50 2.386187 s，burst 版
观测约低 6.8%，但跨批次设备时钟未锁，该幅度仅作提示，不能作为纯投票收益的归一化结论。P2 长 KV
profile 中 attention 约占主阶段 ticks 的 74.6%，后续优先继续拆分 attention 路径并在同条件下验证。

两段 fixed burst 的所有 768 次调用均 `transport=0/status=0/ok=1`；fixed 输出与此前 fixed default 的
全部 rep 逐字节相同。两段 QNN burst 输出与此前 QNN `perf none` 输出逐字节相同。设备身份仍为
kalama / `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，外接 USB 电源在线；
HTP clocks 未锁，设备环境快照的日期不可信。因本轮原始设备输出尚未登记到 manifest，本结果仍为
**ADVISORY**，不是正式资格结果。

复核材料：
- [burst-vote build identity](../../../build/fixed-p2-burst-vote-experiment/build-identity.txt)；
  [第一次 fixed P2 steps](../../../build/fixed-p2-burst-vote-formal-20261215/long/raw/steps.tsv)；
  [第二次 fixed P2 steps](../../../build/fixed-p2-burst-vote-formal-20261215-2/long/raw/steps.tsv)。
- [第一次 QNN burst identity](../../../build/p2-abba-burst-vote/qnn-burst-1/raw/identity.txt)；
  [第二次 QNN burst identity](../../../build/p2-abba-burst-vote/qnn-burst-2/raw/identity.txt)。
- [QNN burst runner](../../../build/p2-abba-default/run_qnn_p2_none.py)（默认保持 `perf none`；可选参数支持本次 `burst`）。

## P2 softmax LUT A/B/A/B（2026-12-15）

为了消除每个 KV code 重复调用 `expf` 的开销，增加显式 `DECODER_BLOCK_FIXED_SOFTMAX_LUT` 实验开关。
查表仍使用原来的 code 差、FP32 累加顺序和输出量化。对所有 65,536 个差值及多个 scale 的单测与原 softmax
逐码一致，默认构建不变。

使用同设备、同 P2 输入、burst vote 和完整 128-step RPC 序列，按 baseline → LUT → baseline → LUT 交错采样；
每段 1 次 warm-up、5 次正式序列。合并 10 个正式样本，丢弃 rep0 warm-up：

| 路线 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: |
| burst baseline | 2.220522 s | 2.215077–2.246979 s | 17.348 ms |
| burst + softmax LUT | 2.051458 s | 2.040444–2.061212 s | 16.027 ms |

LUT 的 P50 观测改善为 **7.61%**。两组全部 768 次调用的 transport/status/`ok` 检查成功；6 个 repetition 的
`hidden_out`、K、V 均逐字节相同。原始输出和 build identity 已与后续 attention LUT A/B 一并归档并登记；
该轮 HTP clocks 未锁，因此仍为 ADVISORY。

## P2 attention scale/mask LUT A/B/A/B（2026-12-15）

在软最大值 LUT 的基础上，新增仅 fixed route 可用的
`DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT`。每个 QK code 的预计算严格复用既有 `fixed_mul` 和 `fixed_add`，
保留两个节点各自的量化/舍入边界：FIRST 图表映射到 scaled-QK，STATEFUL 图映射到 masked-QK。该 LUT 每图
占 128 KiB；默认实现保持不变。单测对 masked/unmasked 两种映射的完整 65,536 码域逐码比较通过；fixed
集成 loopback、simulator 与 SDK 构建也通过。stack audit 为 2,392 bytes（预算 8,192），worker 为
1,848 bytes（预算 4,096）。

基线和候选均由当前源码分别构建，burst vote、softmax LUT、输入和设备保持一致，顺序为 **A baseline → B
候选 → A baseline → B 候选**。每段 1 次 warm-up、5 次正式序列；每个样本是 L=3968→4096 的 128 次完整
单 token RPC wall-time 总和，统计排除 rep0 warm-up：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| A：burst + softmax LUT | 10 | 2.068607 s | 2.046549–2.078352 s | 16.161 ms |
| B：A + attention scale/mask LUT | 10 | 1.586762 s | 1.579032–1.617867 s | 12.397 ms |

候选相对同步 fixed baseline 的 P50 观测改善为 **23.29%**。四组运行的 6 个 repetition 中，`hidden_out`、
K、V 全部逐字节一致；每条正式序列的 transport/status/`ok` 均成功。相较前一轮官方 QNN burst P50
0.812076 s，候选仍约慢 **1.954×**；该 QNN 数字来自不同批次，不是本轮同步 A/B，因此这里只作参考，
不能据此宣称性能已与 QNN 对齐。设备 HTP clocks 未锁，数据为 **ADVISORY**，不是正式资格结果。

完整 softmax/attention LUT build identity、构建产物、设备环境、输入哈希、所有原始 steps 与逐 repetition
输出已归档并登记：[P2 LUT A/B/A/B evidence](../../../artifacts/qnn-evidence/fixed-p2-attention-softmax-lut-abba-20261215.tar.gz)，
SHA-256 `5d9ea46046d5604e348beae34e5a498ad9ea2c69465a00c7af06d9ec4f4f67e2`。

## P2 QK L2 prefetch A/B/A/B（2026-12-15）

在 QK 工作仍为 fixed 长 KV attention 最大阶段的 profile 结果基础上，增加显式
`DECODER_BLOCK_FIXED_QK_PREFETCH` 实验开关：每处理 8 行时，对后续 8 行 key 发起 `Q6_l2fetch_AP`，
仅在剩余可见历史不少于 16 行时执行。默认实现不变。candidate 使用与 control 相同的 burst vote、
softmax LUT、attention scale/mask LUT、QK fast code 和 softmax fast code，只有 prefetch 开关不同。
Hexagon SDK v73 构建和 fixed integration/simulator 回归通过，SDK stack audit 为 2,392 bytes
（预算 8,192），worker 为 1,848 bytes（预算 4,096）。

同设备、同 P2 输入、同 build source 下按 **A control → B prefetch → A control → B prefetch** 交替运行。
每段包含 1 次 warm-up 和 5 次正式序列；单样本为 L=3968→4096 的 128 次完整单 token RPC wall-time 总和。
合并 10 个正式样本并排除 rep0：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| A：无 QK prefetch | 10 | 1.288283 s | 1.263053–1.315258 s | 10.065 ms |
| B：启用 QK prefetch | 10 | 1.131355 s | 1.130652–1.142969 s | 8.839 ms |

候选相对同步 control 的 P50 观测改善为 **12.18%**（A/B 为 1.139×）。四组运行的 3,072 次调用
transport/status/`ok` 检查均成功；A1/B1 与 A2/B2 配对的 6 个 repetition 中，`hidden_out`、K、V
共 36 组文件逐字节一致。HTP clocks 未锁，结果仍为 ADVISORY；这只证明 fixed 实现该实验开关有观测收益，
不表示已经复刻 QNN 的性能或执行映射。

另以带 profile 的 control/candidate build 各跑一次 formal long。排除 rep0 后，逐 repetition 汇总 128 次
调用的 `QK_WORK`，rep1–5 中位数由 **32,771,003** 降至 **18,341,232 ticks**，减少 **44.03%**。
此处 `QK_WORK` 为并行 worker 累计 ticks，不是完整调用 wall time，也不能与顶层 ATTENTION ticks 相加；
profiling 不作为性能 A/B 结论。两次 profile 运行的 transport/status/`ok` 均成功，6 个 repetition 的
`hidden_out`、K、V 共 18 组文件逐字节一致。

### Prefetch distance 对照

另将 lookahead 从 8 行改为 16 行（仍每 8 行触发、每次 fetch 8 行），以同一 no-prefetch control
重新进行 ABBA。16 行候选 P2 合并 P50 为 **1.134349 s**（范围 1.131033–1.136235 s），control 为
**1.295580 s**（1.277437–1.320072 s），观测改善 12.44%；36 组配对输出仍逐字节一致。8 行实验的
候选 P50 为 1.131355 s、改善 12.18%。两轮候选范围高度重叠，改善差仅 0.26 个百分点，不能证明 16 行
lookahead 更优；因此保留实现更简单且本次 P50 略低的 8 行 lookahead，不把这点差异解释为真实收益。

16 行距离实验的源码快照、control/candidate build 和四组设备原始结果已归档并登记：
[prefetch distance A/B/A/B evidence](../../../artifacts/qnn-evidence/fixed-p2-qk-prefetch-distance-abba-20261215.tar.gz)，
SHA-256 `a5ec3719dab35e55016fd6962d163abaf479da37941e234a09317edc0f86cd72`。

完整 control/candidate build、build identity、四组性能运行和两组 profile 运行、设备环境及原始数据已归档并登记：
[P2 QK prefetch A/B/A/B evidence](../../../artifacts/qnn-evidence/fixed-p2-qk-prefetch-abba-20261215.tar.gz)，
SHA-256 `467e3620fdcd326c9722e7020be0352f12cf2713d37362d9e78aeda489b4319d`。

### AV 概率码求和融合（未保留）

测试将 `p_total` 的标量累加从独立遍历移入 AV gather 的既有 KV 遍历，整数加法顺序保持不变；该实验叠加
在 8 行 QK prefetch 配置上。A/B/A/B 的 10 个正式 P2 样本中，control P50 为 **1.132300 s**，
候选为 **1.130836 s**，仅改善 **0.13%**；样本区间明显重叠。3,072 次调用检查均成功，36 组配对
`hidden_out`、K、V 逐字节一致。该收益不足以证明值得保留，故已从源码和 build allowlist 移除。
完整负向实验及源码/build 身份已归档并登记：[AV sum experiment](../../../artifacts/qnn-evidence/fixed-p2-av-psum-abba-20261215.tar.gz)，
SHA-256 `3bf2a33087f949f90a5e1b5a39cbde550fc3d3939d160490e6854cca0b1dae6c`。

## QNN / Fixed P2 交错复测（2026-12-15）

使用官方 QNN formal runner 和同一固定路线候选，在同一 QCS8550、transport 1、相同 P2 hidden/state 下按
**QNN A1 → Fixed B1 → QNN A2 → Fixed B2** 顺序交错运行。两次 QNN formal 均完成全部单元，P2 K4 通过且
无 K3-D 超限；P1 仍在 9 个位置被标记 `NUMERIC_REJECTED`，因此只判读 P2。每次 QNN 与 Fixed P2 均为
1 次 warm-up + 5 次正式序列；hidden 输入 SHA-256 为 `cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688`。

| 路线 | 正式样本数 | P2 P50 | 最小–最大 |
| --- | ---: | ---: | ---: |
| 官方 QNN | 10 | 0.807745 s | 0.798660–0.814165 s |
| Fixed（8 行 QK prefetch） | 10 | 1.133258 s | 1.123792–1.151771 s |

交错窗口内 Fixed/QNN 观测比为 **1.403×**（Fixed 慢 40.30%）。两次 Fixed 的 18 组 `hidden_out/K/V`
跨重复逐字节一致；全部 P2 调用状态和 transport 检查成功。按固定编码逐步比较 Fixed 输出与对应 QNN
正式输出，两轮结果相同：

| 输出 | 相同 code | 最大 code 差 | median row relative-L2 | 最大 row relative-L2 |
| --- | ---: | ---: | ---: | ---: |
| hidden_out | 338,420 / 573,440 | 14 | 4.2949e-4 | 1.5394e-3 |
| K | 76,625 / 81,920 | 2 | 5.2845e-5 | 9.0827e-5 |
| V | 76,315 / 81,920 | 2 | 5.3194e-5 | 1.9568e-4 |

这组数据比跨日/跨批次更有可比性。源码核对确认两者的名义 vote 请求一致：DCVS off、core/bus MAX、
sleep latency 40 us、RPC control latency 100 us；QNN 通过 HTP performance infrastructure 设置，Fixed 通过
`HAP_power` 与 FastRPC latency control 设置。两边 HTP clocks 均未锁定或记录，因此仍是交错条件下的
ADVISORY 观测，而非归一化性能资格结果。结论是 P2 数值语义对齐继续成立，性能仍慢 1.403×；差值不能单独
归因于 QK kernel。两次完整 QNN formal 与 Fixed 原始设备输出、身份、状态快照、steps 和逐输出结果已归档并登记：
[QNN/Fixed P2 interleaved evidence](../../../artifacts/qnn-evidence/qnn-fixed-p2-interleaved-20261215.tar.gz)，
SHA-256 `63eb9abdee6b22be4c4cbf017cfb7c8a05598aca6c75b41bf7262a0343bf3762`。

## P2 softmax sum reciprocal A/B/A/B（2026-12-16）

在既有 burst vote、softmax LUT、attention scale/mask LUT、QK fast code、softmax fast code 和 8 行
QK prefetch 配置上，增加显式 `DECODER_BLOCK_FIXED_SOFTMAX_RECIP_SUM` 候选：当输出 scale 为 2 的幂时，
先计算一次 `1 / sum`，再对每个 softmax 项乘倒数；其他 scale 仍走原除法路径。默认行为不变。
control 与 candidate 使用同一源码快照和其余 build flags，仅此开关不同。Fixed unit、build-contract
（17 tests）、integration/simulator 及 Hexagon SDK builds 均通过；两版 stack audit 均为 2,392 bytes
（预算 8,192），worker 为 1,848 bytes（预算 4,096）。

同设备、同 transport 1、同 P2 hidden/state，按 **control A1 → candidate B1 → control A2 → candidate B2**
运行。每组为 1 次 warm-up + 5 次正式序列；正式样本为 L=3968→4096 的 128 次完整单 token RPC wall-time
总和。排除 rep0 warm-up，合并 10 个正式样本：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| A：原逐元素除以 sum | 10 | 1.132215 s | 1.107488–1.148663 s | 8.845 ms |
| B：预计算 sum 倒数 | 10 | 1.088017 s | 1.079652–1.103597 s | 8.500 ms |

候选相对 control 的 pooled P50 观测改善为 **3.90%**（A/B 为 1.0406×）；两组样本范围未重叠。四组共
3,072 次调用的 transport、status、backend、worker 数、KV length 和 `ok` 检查均符合预期。A1/A2/B1/B2
的 rep1–5 中，`hidden_out`、K、V 每种各 20 份输出逐字节一致。设备时钟未锁，因此性能仍是 ADVISORY
观察。此轮没有重跑 QNN，不能据此更新 QNN/Fixed 性能比；此前交错观测的 QNN/Fixed P2 比值仍为 1.403×，
后续 12 月 16 日的 QNN/Fixed 新交错结果见下一节；整体性能对齐尚未完成。

另以同一 P2 输入分别运行一次 profile build，仅用于阶段归因。排除 rep0 后，每个 128-call 序列的
`SOFTMAX_WORK` 累计 worker ticks（rep1–5 中位数）由 **8,164,862** 降至 **5,317,949**，减少
**34.87%**；`QK_WORK` 基本不变（**18,348,123** → **18,327,736**，−0.11%）。这些是 worker ticks，
不是完整调用 wall time，也不能与顶层 `ATTENTION` 相加。当前 profile 中 QK 仍是最大的 attention worker
阶段；profile run 只作诊断，不纳入 wall-time A/B。

完整 control/candidate build、build identity、四组性能运行、两组诊断 profile、设备原始输出、逐步状态及时长、
源码和测试已归档并登记：
[P2 softmax reciprocal A/B/A/B evidence](../../../artifacts/qnn-evidence/fixed-p2-softmax-recip-abba-20261216.tar.gz)，
SHA-256 `831e5fe69edbb5e7a0aa97a3611b66930d855998661f555299fcc290d6b096f2`。

## Softmax 候选后的 QNN / Fixed P2 新交错复测（2026-12-16）

在同一 QCS8550、transport 1 上，按 **官方 QNN A1 → Fixed 候选 B1 → 官方 QNN A2 → Fixed 候选 B2**
运行。QNN 使用两次完整 formal，Fixed 使用 `DECODER_BLOCK_FIXED_SOFTMAX_RECIP_SUM` candidate；两条路线均
使用同一 P2 hidden 序列（SHA-256 `cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688`）
和各自冻结的 KV 初态。每次 P2 均为 1 次 warm-up + 5 次正式序列，正式样本均是 L=3968→4096 的
128 次完整单 token RPC wall-time 总和：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| 官方 QNN | 10 | 0.810489 s | 0.805303–0.815637 s | 6.332 ms |
| Fixed（softmax sum reciprocal） | 10 | 1.086701 s | 1.083187–1.103707 s | 8.490 ms |

交错窗口内 Fixed/QNN 观测比为 **1.3408×**（Fixed 慢 **34.08%**），比 12 月 15 日的 1.403× 低；
两边 HTP clocks 仍未锁定，不能将这次观测称为频率归一化的资格结果。QNN 两轮 P2 K4 均通过且没有
P2 K3-D 超限；P1 仍各有 9 个位置 K3-D 超限，只报告 P2。两轮 Fixed 共 1,536 次调用的 transport、
status、backend、worker 数、KV length 和 `ok` 检查均成功。两条路线的 P2 输出在各自重复间逐字节一致。

对 10 组正式重复按 QNN 编码逐位置比较，结果为：

| 输出 | 相同 code | 最大 code 差 | median row relative-L2 | 最大 row relative-L2 |
| --- | ---: | ---: | ---: | ---: |
| hidden_out | 676,840 / 1,146,880 | 14 | 4.2949e-4 | 1.5394e-3 |
| K | 153,250 / 163,840 | 2 | 5.2845e-5 | 9.0827e-5 |
| V | 152,630 / 163,840 | 2 | 5.3194e-5 | 1.9568e-4 |

因此 softmax 优化保持了此前 P2 数值结果，并把交错性能差距进一步缩小，但仍慢 34.08%，QNN 对齐任务
仍未完成。两次 QNN P2 formal identity、步骤和原始输出、两次 Fixed 完整输出及 candidate build identity
已归档：[QNN/Fixed P2 softmax reciprocal interleaved evidence](../../../artifacts/qnn-evidence/qnn-fixed-p2-softmax-recip-interleaved-20261216.tar.gz)，
SHA-256 `8982f07ca252c490011a1e1e8c47f5e0ff5d9e75fd7c33b87d603ef895bc25c2`。

## P2 QK Q52 整数乘子 A/B/A/B（2026-12-16，未保留）

为减少每个可见 KV 行的 QK 输出量化开销，测试了显式 `DECODER_BLOCK_FIXED_QK_INT_MULTIPLIER`
候选：每个 head 预备 Q52 乘子，以整数乘法和精确的边界保护替代常见路径中的 double 运算；输入范围、
溢出风险或舍入边界不安全时回退现有 QK fast-code 路径。候选依赖
`DECODER_BLOCK_FIXED_QK_FAST_CODE`，不改变默认构建。逐码单测覆盖边界和 200,000 组确定性随机输入，
fixed integration/simulator 通过；Hexagon SDK control/candidate build 及 stack audit 通过，两版主调用栈
均为 2,392 B（预算 8,192 B），worker 为 1,848 B（预算 4,096 B）。

在同一 QCS8550、transport 1、同 P2 hidden/state 和其余相同 build flags 下，按
**control A1 → Q52 B1 → control A2 → Q52 B2** 运行；每组 1 次 warm-up + 5 次正式序列，每个序列为
L=3968→4096 的 128 次完整单 token RPC。排除 rep0，合并 10 个正式样本：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| A：现有 QK fast code | 10 | 1.089425 s | 1.082833–1.108240 s | 8.511 ms |
| B：Q52 整数乘子 | 10 | 1.099877 s | 1.061719–1.106781 s | 8.593 ms |

候选 P50 反而高 0.96%，两组范围明显重叠，没有证明性能收益，因此不保留该实现和 build switch；
此前 QNN/Fixed P2 交错差距仍为 1.3408×，本实验没有重跑 QNN，也不改变该对照结论。四组共 3,072 次调用
均通过 transport/status/backend/worker/KV length/`ok` 检查；rep0–5 的 `hidden_out`、K、V 在 control
与 candidate 间逐字节一致。HTP 时钟未锁，数据仅为 ADVISORY。完整 build、identity、设备输出、状态、
源码与测试已归档：[P2 QK Q52 multiplier A/B/A/B evidence](../../../artifacts/qnn-evidence/fixed-p2-qk-int-multiplier-abba-20261216.tar.gz)，
SHA-256 `9f094a63f8ca9048be6675d6aacfa27c51dbdf96aeed6b7063472ae4bce547f8`。

## P2 QK 四行展开 A/B/A/B 与 QNN 交错复测（2026-12-16）

Q52 整数乘子没有实测收益后，下一候选直接针对 profile 中最大的 attention worker：显式开关
`DECODER_BLOCK_FIXED_QK_UNROLL4` 使 HVX QK 循环每次最多处理四行，而非两行；每行仍执行原有 dot、
归约和量化表达式。该 fixed-only 变体不改变默认构建。fixed unit、build-contract（18 tests）、
integration/simulator、Hexagon SDK build 和 stack audit 均通过；两版主调用栈为 2,392 B（预算 8,192 B），
worker 为 1,848 B（预算 4,096 B）。

同设备、同 transport 1、同 P2 hidden/state 和其余相同 flags，连续执行两轮
**control A1 → candidate B1 → control A2 → candidate B2**。每个 run 为 1 次 warm-up + 5 次正式序列，
每个序列是 L=3968→4096 的 128 次完整单 token RPC；合并两轮、排除 rep0 后共 20 个正式样本：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| A：两行循环 | 20 | 1.087783 s | 1.070532–1.100231 s | 8.498 ms |
| B：四行展开 | 20 | 1.075150 s | 1.051335–1.083307 s | 8.400 ms |

candidate 的 pooled P50 观测改善为 **1.16%**（A/B 为 1.0118×）；两轮单独比较方向一致，但样本范围重叠，
且 HTP clocks 未锁，因此只视为 ADVISORY 观测，不声称频率归一化收益。两轮 8 个 build/run 的 rep0–5
中，`hidden_out`、K、V 全部逐字节一致。另以同 flags 的 profile build 对照，rep1–5 的 128-call
`QK_WORK` worker ticks 中位数由 **18,335,974** 降至 **17,709,938**（−3.41%），顶层 `ATTENTION`
ticks 中位数由 **8,101,700** 降至 **7,943,105**（−1.96%）。profile tick 不是 wall time，worker 子段不可
与顶层 ATTENTION 相加。

随后用官方 QNN burst runner 和 unroll4 candidate，在同一 transport 按
**QNN A1 → Fixed B1 → QNN A2 → Fixed B2** 重新交错采样；每组仍为 1 次 warm-up + 5 次正式 P2 序列。
QNN 两轮记录相同的 binary/context/input hashes，且输出逐字节一致；Fixed 两轮输出彼此一致，并与此前
softmax reciprocal Fixed 输出逐字节相同：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| 官方 QNN burst | 10 | 0.812264 s | 0.798702–0.845090 s | 6.346 ms |
| Fixed（softmax reciprocal + QK unroll4） | 10 | 1.076384 s | 1.051754–1.088687 s | 8.409 ms |

交错窗口内 Fixed/QNN 为 **1.3252×**（Fixed 慢 **32.52%**），较此前 1.3408× 观测略有缩小，但仍远未对齐。
Fixed 的全部 1,536 次调用 transport/status/backend/worker/KV length/`ok` 检查成功；QNN runner 的两轮
P2 sequence 均完成。此次不改变先前 QNN code 质量结论：Fixed 输出与此前逐码比对的 candidate 完全相同；
P1 的 K3-D 超限也仍未解决。QNN/Fixed 性能复刻任务继续未完成。

完整 control/candidate builds、两轮 ABBA、profile 对照、QNN/Fixed 交错设备输出、身份快照、源码和测试已归档：
[P2 QK unroll4 and QNN interleaving evidence](../../../artifacts/qnn-evidence/fixed-p2-qk-unroll4-abba-20261216.tar.gz)，
SHA-256 `9de91e9ac8361f21a89f6af75b533743ddc492f13240b22c7153a1cff8d825a1`。

另将候选内层两行处理显式展开，试图消除 disassembly 中仍出现的两次 hardware loop。单轮 P2 ABBA 中，
control P50 为 **1.086351 s**，显式展开 candidate 为 **1.074475 s**（观测改善 1.09%）；输出逐字节一致，
范围重叠，未显示相对较简单实现的额外收益，因此源码保留较简单的两行 pair 循环。该 v2 源码、build identity
和设备数据另行归档：[QK unroll4 static-expansion experiment](../../../artifacts/qnn-evidence/fixed-p2-qk-unroll4-static-expansion-abba-20261216.tar.gz)，
SHA-256 `e6aecad5fa5afe95c4bd1788ad06ef46c4232061324005ff3986526f128ce62e`。

## P2 QK query 向量归约 A/B/A/B（2026-12-17，未保留）

在保留的四行 QK 变体上，试验用 HVX 中心化 64 个 unsigned query code，并以 vector dot/reduction
计算 `q_total`，减少逐元素求和与 query 转换。候选使用对齐 scratch，避免对未保证对齐的 RoPE 输入做
向量读取；该实验只通过显式 fixed-only build flag 启用。Hexagon SDK build、stack audit、fixed
integration 和 simulator 均通过；主调用栈为 2,392 B、worker 为 1,848 B。

同设备、transport 1、同 P2 hidden/state 和相同其余 build flags，完成两轮
**control A1 → candidate B1 → control A2 → candidate B2**。每轮为 1 次 warm-up + 5 次正式 128-call
P2 sequence，按 20 个正式 sequence 的完整 RPC 耗时求 pooled P50：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| A：标量 `q_total` | 20 | 1.077174 s | 1.047697–1.091945 s | 8.415 ms |
| B：HVX query 归约 | 20 | 1.075505 s | 1.044127–1.096487 s | 8.402 ms |

pooled P50 仅观测快 **0.155%**，两轮方向不一致：第一轮 candidate 快 0.61%，第二轮 candidate 慢
0.14%；两组样本范围均明显重叠，HTP clocks 未锁，不能确认性能收益。因此该候选已从维护源码、构建
allowlist 和测试移除，当前保留的四行 QK 实现不变。8 个 run、rep0–5 的 `hidden_out`、K、V 共 144
份输出逐字节一致；6,144 次调用的 transport、status 与 `ok` 检查全部通过。该轮没有重跑 QNN，不更新
此前 QNN/Fixed P2 **1.3252×** 的交错观测。

候选源码、control/candidate builds、两轮 ABBA 原始输出和身份记录已归档：
[QK query vector reduction experiment](../../../artifacts/qnn-evidence/fixed-p2-qk-query-vector-abba-20261217.tar.gz)，
SHA-256 `bd1ea922db268f02812f2752a6396b657960d42e426c722be510c95e7ecb0091`。

## P2 softmax unsigned-max HVX A/B/A/B（2026-12-17）

Fixed profile 显示长 KV attention 是主耗时。下一候选只将 softmax LUT 第一遍的 unsigned max 扫描改为
HVX 向量归约；对不满足向量对齐的输入保留 scalar fallback。其后的 exp-table lookup、FP32 累加顺序和
量化表达式均未改变。新增 Hexagon simulator 精确测试覆盖 N=1/2、63/64/65、127/128/129、4096 及
unsigned 极值；测试、fixed integration、19 项 build-contract、Hexagon SDK build 和 stack audit 均通过。

同设备、transport 1、同 P2 hidden/state 和相同其余 build flags，完成两轮
**control A1 → candidate B1 → control A2 → candidate B2**。每轮为 1 次 warm-up + 5 次正式 128-call
P2 sequence，按 20 个正式 sequence 的完整 RPC 耗时求 pooled P50：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| A：scalar unsigned max | 20 | 1.076106 s | 1.049323–1.089966 s | 8.407 ms |
| B：HVX unsigned max | 20 | 1.073073 s | 1.066959–1.083359 s | 8.383 ms |

pooled P50 观测改善 **0.28%**；两轮分别为 **0.40%** 和 **0.20%**，方向一致但样本范围重叠，HTP clocks
未锁，因此仍是 ADVISORY 结果。8 个 run、rep0–5 的 `hidden_out`、K、V 共 144 份输出逐字节一致；
6,144 次调用的 transport、status、backend、worker、KV length 和 `ok` 检查全部通过。该变体作为显式
fixed-only 开关 `DECODER_BLOCK_FIXED_SOFTMAX_LUT_MAX_HVX` 保留，且必须与
`DECODER_BLOCK_FIXED_SOFTMAX_LUT` 一起启用；默认实现不变。尚未重跑 QNN，故不据此更新此前
QNN/Fixed 1.3252×交错观测；QNN 性能对齐仍未完成。

候选源码、simulator 测试、control/candidate builds 和两轮 ABBA 原始输出已归档：
[softmax max HVX experiment](../../../artifacts/qnn-evidence/fixed-p2-softmax-max-hvx-abba-20261217.tar.gz)，
SHA-256 `90899597e6782bfd5a3d648b10e7e84661f98d1a544653d54534f318ac622490`。

## P2 softmax LUT 输出缓冲复用 A/B/A/B（2026-12-17，未保留）

在上述 softmax max HVX 变体上，试验将 exp-table code 暂存到最终 `uint16_t` 输出缓冲，再按原顺序转成
FP32 并累加；候选与 control 的唯一差别是暂存位置。Host exactness、Hexagon simulator 边界测试、SDK build
和 stack audit 均通过；两版输出逐字节一致。

同设备、同 P2 hidden/state 和其余相同 flags，完成两轮 ABBA，共 20 个正式 sequence：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| A：FP32 scratch | 20 | 1.071082 s | 1.050335–1.079387 s | 8.368 ms |
| B：输出缓冲暂存 | 20 | 1.077956 s | 1.060726–1.096522 s | 8.422 ms |

candidate 慢 **0.64%**；两轮分别慢 0.64% 和 0.75%。8 个 run、rep0–5 的 `hidden_out`、K、V 共 144
份输出逐字节一致，6,144 次调用的 transport/status/backend/worker/KV length/`ok` 检查全部通过。尽管
数值语义正确，性能退化方向复现，因此已移除暂存 helper、build flag 和对应测试；维护代码继续使用原有
FP32 scratch。未重跑 QNN，也不更新此前的 QNN/Fixed 交错性能比。

负向实验的源码、tests、builds 和两轮设备输出已归档：
[softmax LUT output-reuse experiment](../../../artifacts/qnn-evidence/fixed-p2-softmax-lut-output-reuse-abba-20261217.tar.gz)，
SHA-256 `05299e99f39997c283f5c33d364fd8f1a43c303308938526052b64b3ade52943`。

## P2 KV-head 分组调度 A/B/A/B（2026-12-16 UTC，未保留）

**假设**：让同一 worker 连续处理共享 KV head 的 query heads 可能改善访问局部性。候选仅改变 fixed
attention 的 head 到 worker 分配，每个 head 内部算术不变；这不是对 QNN 调度的已验证复刻。两版均启用
burst、softmax LUT 与 HVX max、attention LUT、QK fast/unroll4/prefetch 和 softmax fast/reciprocal。
Hexagon simulator 的合成输入 block 事务测试通过，但它不验证设备并行调度。

在 serial SHA-256 为 `8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1` 的
QCS8550、transport 1，使用 manifest 校验的同一组 P2 输入，执行两轮 A→B→A→B；每次包含一次 warm-up
和五个正式序列，每个序列对 128 次完整调用的 `end_ns-start_ns` 求和。未验证 HTP 锁频，结果为 ADVISORY：

| 路线 | 正式样本数 | P2 P50 | 最小–最大 | 每步 P50 平均 |
| --- | ---: | ---: | ---: | ---: |
| A：原 head 调度 | 20 | 1.073951 s | 1.069487–1.083836 s | 8.390 ms |
| B：KV-head 分组调度 | 20 | 1.116774 s | 1.082352–1.128423 s | 8.725 ms |

合并 P50 候选慢 **3.99%**，两轮分别慢 **3.92%**、**3.96%**。8 个 run 共 6,144 次调用的 transport、
status、magic、backend、worker、KV length 和 `ok` 检查通过；rep0–5 的 hidden、K、V 共 144 份输出
逐字节一致。未采集 cache 计数器，不能确定退化机制；未重跑官方 QNN，不更新历史 QNN/Fixed 比值。
候选未满足性能门槛，已撤回，默认调度不变。后续应先对 QK 归约或数据流建立可测的单变量假设，再按
同设备交错、逐码一致和完整调用耗时判定。

候选源码、构建身份、simulator 日志和设备原始输出：
[KV-head 分组实验](../../../artifacts/qnn-evidence/fixed-p2-kvgroup-abab-20261216.tar.gz)，
SHA-256 `3b88cf87dcec4b867cf4d884f2188567f26e0e4d96c0024d7d7d7e5b483cb14d`。

## 身份与复核材料

- Dynamic/QNN 交替复测与官方 QNN 身份：[P1 A-B-A-B 报告](./p1-dynamic-qnn-ab-rerun-20261215.md)。
- 完整 fixed formal 设备输出：[fixed-p1-replica-20261215-formal-full](../../../build/fixed-p1-replica-20261215-formal-full/)。
- Fixed P1 全序列分段计时：[fixed profile.tsv](../../../build/fixed-p1-profile-formal-short-20261215/short/raw/profile.tsv)。
- QNN 本轮 formal identity：[identity.txt](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/formal-current-p2-20261215/identity.txt)；
  P2 sequence timings：[timing_sequences.tsv](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/formal-current-p2-20261215/P2/sequence/timing_sequences.tsv)；
  P2 原始输出身份：[outputs.sha256](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/formal-current-p2-20261215/P2/sequence/process1/outputs.sha256)；
  采集与时长汇总文件 SHA：[summary.sha256](../../../../QCS8550_Decoder_Quant/build/qnn-phase0/p03c-host/formal-current-p2-20261215/summary.sha256)，其中
  `timing_sequences.tsv` SHA-256 为 `9fff9ed0907c14ee448de4396b3336d98841d286886b5297264906ab164ff197`。
- 当前 fixed P2 完整调用：[build identity](../../../build/fixed-p2-current-formal-long-20261215/build-identity.txt)、
  [inputs.sha256](../../../build/fixed-p2-current-formal-long-20261215/inputs.sha256)、
  [steps.tsv](../../../build/fixed-p2-current-formal-long-20261215/long/raw/steps.tsv)、
  [outputs.sha256](../../../build/fixed-p2-current-formal-long-20261215/long/raw/outputs.sha256)。
- 当前 fixed P2 阶段归因：[profile build identity](../../../build/fixed-p2-profile-formal-long-20261215/build-identity.txt)、
  [profile.tsv](../../../build/fixed-p2-profile-formal-long-20261215/long/raw/profile.tsv)、
  [outputs.sha256](../../../build/fixed-p2-profile-formal-long-20261215/long/raw/outputs.sha256)。
- Dynamic 代表点分段计时：[dynamic attr.tsv](../../../build/dynamic-p1-profile-runprofile-20261215/raw/attr.tsv)。
- 验收输出：[verdict.tsv](../../../build/fixed-p1-replica-20261215-formal-full-verdict/verdict.tsv)、
  [timing.tsv](../../../build/fixed-p1-replica-20261215-formal-full-verdict/timing.tsv)、
  [targets.tsv](../../../build/fixed-p1-replica-20261215-formal-full-verdict/targets.tsv)。
- 对照归档：`/home/maxin/Code/QNN/QCS8550_evidence/qnn-0.3c-formal-d2.tar.gz`，SHA 与当前
  `artifacts/manifest.sha256` 登记值一致。
- Build source commit：`9bfd71c9073678c23c8b47422ffba3dbc7bec99f`；设备 serial 仅记录 SHA-256：
  `8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
- 共同输入 `hidden_short.f32` SHA-256：
  `500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c`。

关键文件 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| `build-identity.txt` | `3b4e3759fc512906403bac494df3d8697b57851348235f49ee9bc18e60a882d8` |
| `inputs.sha256` | `85670ae696cc458b34af7240ed8cedc47dbad9db6941a1137306d5dc4d4d056f` |
| short `steps.tsv` | `6ac83d2cb5f331da674a3aa6647bacc06969c2ec21943030b07c2094d8992125` |
| long `steps.tsv` | `02dc177be70cbeeb3d275c309133bdc7b6d8a4923d42862d81e852fb78a120d8` |
| `verdict.tsv` | `2c2cf7f118986f65a777dd083d3d501ac1dd2e0cc736cb50fda2ba77999a3891` |
| `timing.tsv` | `b2607cc772b5de610837fb144bcf2ebfbf957536fe951cb8381c930fe04df685` |
| Fixed profile `profile.tsv` | `cda1fb2881da5b8d1efae2f209a896ddd27950368f3809013055e05ed2241c11` |
| Dynamic profile `attr.tsv` | `0f68956dedfe4825abd5e62633273c8c57bf1897a121cb82270007e84197bdea` |
