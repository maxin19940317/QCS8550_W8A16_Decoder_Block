# T512 prefill 的 QNN 与 dynamic 同输入对照

2026-12-11 在同一台契约设备上依次执行 QNN smoke、dynamic 默认 HMX profile、QNN smoke。
两条路线均从空 KV 调用一次 T512，使用已登记的 Q3 校准 hidden，输入 SHA-256 为
`f713db748fcdb14b9262952ec5fa2646626d8c883860fdb54355fde50fc2c189`。
设备时钟未锁定，QNN 为 `--perf none`，dynamic 使用默认 TURBO 投档。结果为 ADVISORY。

| 路线 | T512 完整调用 wall | 样本 |
| --- | ---: | --- |
| QNN | 47.695、45.790 ms | 前后各一次 smoke |
| dynamic 默认 HMX，8 行块 | 633.739 ms | 1 次预热，5 次记录取 p50，范围 625.154–635.383 ms |

dynamic 的 p50 是两次 QNN smoke 的 13.29–13.84 倍。两边均计入输入准备、执行、hidden 输出交付及
512 行 KV 提交，均单列会话装载。QNN 的入参有限值预扫、诊断用 KV 镜像及校验在计时外，dynamic 的
有限值检查在 DSP 计时内。QNN 输出 U16 hidden 与 KV，dynamic 输出及缓存用 FP32。QNN 两次 smoke
均将长度从 0 推进到 512，随后到 513，hidden、K/V 和末态 KV 逐字节一致。Q3 数值门和生产输入的
正式采样仍待完成。

## Dynamic 的分段与对照

下表先按每次调用累加对应 qtimer 段，再对各组独立取 p50。投影组的 O 段含 attention 输出量化，
down 段含残差与有限值检查。attention 含 head worker 调度。各组独立取中位数，相加会与 wall p50
略有出入。

| 组 | 默认 HMX T512 p50 |
| --- | ---: |
| q/k/v、O、gate/up、down | 240.937 ms |
| QKV 与 FFN 准备、bias/RoPE | 156.101 ms |
| SwiGLU 与 down 输入量化 | 135.556 ms |
| QK、softmax、AV | 85.249 ms |
| KV 与 hidden 提交 | 3.272 ms |
| Host wall 减已计 DSP 段 | 11.756 ms |

Dynamic 的 8 行块调用 64 次七投影。HMX 以固定 64 行微内核处理两个 U8 平面，每个输出 tile 将
权重搬入 VTCM，执行两次 K 方向循环并读回，再合并成 INT64，按 token 与输出通道的比例恢复 FP32。
按源码循环推导，七投影一遍共有 14,909,440 字节 INT8 权重，8 行块累计约 954.2 MB 的 VTCM 权重
写入，32 行块约 238.6 MB。此数为软件搬运量，DDR 实际流量待硬件计数器测量。

attention 按 token 扫可见 FP32 KV，从第 64 个可见位置开始按 head 分给四个 worker，T512 共发生
449 次此类派发。FFN 中段逐元素执行 FP32 SwiGLU，每个 token 再计算 amax 并转换成 A16。

下列两组各用一个 A/B 执行件在组内轮换块大小，每个 arm 记录 6 次，剔除预热。T512 的 hidden 和
KV 在所有这些 arm 间逐字节一致。两组执行件先后运行。

| Dynamic 量化 | 1 行块 | 8 行块 | 32 行块 |
| --- | ---: | ---: | ---: |
| 标量 | 1558.307 ms | 629.103 ms | 577.206 ms |
| 实验版逐位一致 HVX | 1221.761 ms | 439.571 ms | 385.442 ms |

标量组从 8 行扩大到 32 行，wall 下降 8.2%，投影组从 237.177 降至 182.972 ms。两组的 8 行结果
相差 30.1%，主要减少准备和 FFN 中段耗时。两组的 attention 分段都约 84 ms。所测最快实验组合
仍约为两次 QNN smoke 的 8.1–8.4 倍。

## QNN 算子轨迹

另用同一 T512 context 和同一校准输入执行一次详细 optrace。该次的 hidden、K/V 原生输出与前一
QNN smoke 的 T512 输出逐字节一致。七个投影以及 QK、AV 都有 HMX 事件，softmax 和 SwiGLU 有
HVX 事件。图对整片 T512 使用预先标定的定点编码，投影为 U16 激活乘每输出通道 INT8 权重，QK 和
AV 使用 U8 K/V 操作数。这样省去逐 token 的 amax、浮点回写和再量化，也把逐 token 的 QK/AV 改成
批量矩阵乘。轨迹中的 DMA 与 VTCM 搬运在图内调度。

详细 profile 的 QNN-net-run 单次执行为 135.116 ms，SDK 的 accelerator execute 计数为 35.531 ms。
两者属于启用 optrace 的单独采集。按 profile 中的命名算子计数，七个投影合计 1,764,662 cycles，
QK 到 AV 的主链（含缩放、掩码与布局转换）为 18,850,672 cycles，SwiGLU 主链为 5,244,663 cycles。
这些计数用于识别图内耗时分布，无法与 dynamic 的 Host wall 或 DSP qtimer 分段逐项相减。

## 归档

`qnn-evidence/t512-qnn-dynamic-diagnostic-20261211.tar.gz` 已登记。归档内含原始 TSV、
QNN profile 和 optrace、输出、输入与构建摘要、设备身份和复算脚本。复算脚本先检查归档 SHA-256，
再核对同一输入、设备身份、调用结果及输出字节并计算表中数值。

T512 分析文件的本机持久副本位于仓库外的
[`QCS8550_evidence/qnn-t512-optrace-20261211/`](../../../../QCS8550_evidence/qnn-t512-optrace-20261211/)；
这些文件不随 Git 仓库分发。目录中原始归档的 SHA-256 为
`3b646b1cc5b473ec05abae520a086a1c1045cd7a45e54d3f26f8c440085bdcf8`，与 manifest 一致。
独立的 `optrace.json` 和 `profile.csv` 从该归档提取，其 SHA-256 分别为
`02ca7e67192df16158c999e78c3e18592dcfdc232311fec4fce02eb733b31f11` 和
`b6210b49b3b7ed108f53b7ccc16f7d036c2e25a5e31a808970ab9fd0549a7668`。
HTML 摘要不在原归档内，其 SHA-256 为
`a5d5d2a16ede9e98ec3a2e0aa6848be358a6b1d2b294d7dd2f42aee80a5b68e2`；
其 8144 个 HTP 实例及五条资源时间线起止点与归档内 optrace 一致。
