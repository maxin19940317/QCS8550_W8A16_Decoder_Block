# Dynamic T512 的 attention 派发合并与 K/V 复用

2026-12-11，同一 QCS8550、已登记的场景输入和 TURBO 投档。三臂使用同一个 32 行
profile 执行件，开启精确量化、精确缩放和精确残差。每臂一次预热、六次采样，轮换顺序。
耗时未锁频，属 ADVISORY。

| Attention 路径 | 调用 wall p50 | wall min–max | Attention p50 | 派发次数 | 调用线程等待 p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 逐行派发 | 304.014 ms | 301.949–305.103 ms | 88.052 ms | 449 | 0.146 ms |
| 合并派发 | 299.577 ms | 298.164–301.269 ms | 84.153 ms | 15 | 0.125 ms |
| 合并派发与 K/V 复用 | 290.081 ms | 287.359–291.120 ms | 75.068 ms | 15 | 0.012 ms |

相比逐行派发，合并派发节省 4.437 ms，再加 K/V 复用节省 9.496 ms。合计整次调用
下降 **4.58%**，attention 下降 **14.75%**。Attention 按每样本的 QK、softmax、AV
计时之和取中位数。调用线程等待只计本线程完成工作后等待 worker 的时间。

候选只处理空 KV 的 T512。可见历史少于 64 行的 query 沿用单线程路径，其余 query
在每个投影块内一次派发。32 行块的首个并行派发只覆盖位置 63，后续有 14 个完整块，
合计 15 次。K/V 复用让同一 head 的两个相邻 query 在共有的因果前缀上共用向量载入。
每个 query 使用自己的 softmax 累加与 AV 的四路累加树，独立处理最后的可见行。

三臂的 T512 hidden、K/V、后续 decode hidden 和 513 行末态 K/V 各自逐字节一致。
原有 512 行前缀在后续 decode 中逐字节保留。三臂每次调用的 softmax 和 SwiGLU
分别执行 1,838,592 和 2,490,368 次 expf。v73 模拟器的 12 个逐位对照覆盖
单双数 query、四路归约边界、最大可见行数和原位输出。

另用无 profile 的逐行派发与 K/V 复用构建跑同设备 smoke。short、long 和 T512 共
12 份输出逐字节一致，后续 decode 均提交到长度 513。复用版入口链栈审计为
4568/8192 B，worker 链为 3648/4096 B。候选增加每个 worker 512 个 FP32 分数的
会话工作区，四个 worker 共 8192 B。

显式构建开关 `-DDECODER_BLOCK_T512_ATTN_BATCH=1` 启用合并派发，设为 `2` 再启用
K/V 复用。实验使用 `-DDECODER_BLOCK_PREFILL_BLOCK=32`。三臂对照用
`--profile -DDECODER_BLOCK_T512_ATTN_AB` 构建，再以 `--variant t512-attn-ab`
采集。精确算术开关见归档中的执行件身份。

原始记录、执行件、构建身份和复验脚本已登记为
`source/t512-attention-batch-ab-20261211.tar.gz`。在仓库根目录运行归档中的
`replay.py`，参数为归档路径。复验检查清单 SHA-256、设备身份、输入、执行件、
三臂调度和输出，再重算表中各项。无 profile 的 smoke 同样登记为
`source/t512-attention-batch-smoke-20261211.tar.gz`，归档中的 `replay.py` 可复验
三个场景的输出和 T512 长度提交。≤150 ms 的阶段门槛仍待其他优化后的整体验证。

## 四行 QK panel 复用

在 64 行投影、INT32 合并、四 worker 前处理和 HVX 输入检查的当前候选上，继续把相邻
query 的 QK panel 从两行扩成四行。四个 query 在共有因果前缀上只载入一次 K；softmax
仍逐行调用标量 `expf`，AV 仍按两行一组复用 V，并保持每个 query 原有四路累加树和尾部
顺序。四行路径是显式模式 `-DDECODER_BLOCK_T512_ATTN_BATCH=3`，两行模式 `=2` 保留为
同轮基线。

四臂使用同一个 profile 执行件，每臂一次预热、八次采样，轮换顺序。结果如下，attention
为 profile 中覆盖整次 worker attention 的归因段。

| Attention 路径 | 调用 wall p50 | wall min–max | Attention p50 | 派发次数 |
| --- | ---: | ---: | ---: | ---: |
| 逐行派发 | 244.501 ms | 242.091–248.492 ms | 85.713 ms | 449 |
| 合并派发 | 238.860 ms | 228.885–246.621 ms | 81.462 ms | 8 |
| 两行 K/V 复用 | 228.877 ms | 224.426–231.167 ms | 72.393 ms | 8 |
| 四行 QK、两行 AV 复用 | 224.543 ms | 222.065–225.323 ms | 66.973 ms | 8 |

四行臂相对同轮两行基线，完整调用下降 **1.89%**，attention 归因段下降 **7.49%**；
相对逐行臂，完整调用下降 **8.16%**。四臂的 T512 hidden、K/V、后续 decode hidden
和 513 行末态 K/V 均逐字节一致。模拟器覆盖 18 个批处理形状，四行输出与逐行路径整块
`memcmp` 一致。

无 profile 的四行正式执行件另跑 short、long 和 prefill 各六次。T512 完整调用 p50 为
**205.003 ms**，范围 203.580–212.779 ms；后续 decode p50 为 3.089 ms。六次输出各自
逐字节稳定，且 short、long、prefill 共 12 类输出与已登记两行候选逐字节一致。入口链栈
为 5168/8192 B，worker 链为 3776/4096 B。

原始四臂输出、正式运行、两个执行件、构建身份、源码快照和复验脚本登记为
`source/t512-attention-quad-ab-20261211.tar.gz`。归档中的 `replay.py` 会重算上述四臂与
正式统计，并对照已登记两行候选。当前结果仍未达到阶段 3 的 ≤150 ms 门槛。
