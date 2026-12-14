# T512 Attention 归一化与定点探针

日期 2026-12-14。归一化候选使用同一 QCS8550、已登记的输入、四行 QK 和
向量 softmax。两臂在同一 profile 执行件内交替，每臂一次预热、六次计时采样。
未锁频，计时结果为 ADVISORY。

## 一次倒数加 HVX 乘法

空 KV T512 批处理 attention 的每个 head 共用一次 FP32 倒数，乘回 64 个输出。
分母等于 1 时保留原值，分母在 [1, 512] 以外时沿用逐元素除法。QK、softmax
和 AV 的计算及归约顺序保持原样。候选由 `-DDECODER_BLOCK_T512_ATTN_RECIP`
显式启用。用 `--profile -DDECODER_BLOCK_T512_NORM_AB` 构建两臂，runner
传 `--variant t512-norm-ab`。

| 路径 | 归一化 worker 平均时间 p50 | Attention 段 p50 | T512 wall p50 | wall min–max |
| --- | ---: | ---: | ---: | ---: |
| 逐元素除法 | 1.492 ms | 63.442 ms | 164.771 ms | 164.120–167.745 ms |
| 一次倒数加 HVX 乘法 | 0.112 ms | 61.796 ms | 165.459 ms | 161.081–167.998 ms |

归一化列把每次调用四个 worker 的计时和除以四，计时包含其各自的采样开销。
归一化与整个 attention 段均下降，完整调用 p50 上升 0.688 ms。两臂 wall 范围重叠，
现有证据不足以晋级性能。无 profile 候选另按一次预热、五次采样得到
**135.735 ms** p50，范围 134.510–137.450 ms。

无 profile 候选 T512 hidden 相对 CPU 参考最坏逐行 relative L2 为 **6.17967e-5**，
max_abs 为 **2.04086e-4**，0 行超限。KV 与独立 CPU 参考逐字节一致；short、long
和后续 decode 输出与已登记的逐元素除法版本逐字节一致，后续长度为 513。
栈审计显示无 profile 候选入口链为 5312/8192 B、worker 链为 3904/4096 B。

## 用真实 T512 输入筛查定点格式

独立 CPU probe 保留 FP32 KV 对外接口。在 QK 中，每 query head 做 INT16 量化，
每 key row/head 单独量化。AV 的概率使用 U16，完整的 32 行 V panel 按输出通道
量化，当前未完成的 panel 使用 FP32。这一排程在 panel 闭合后才使用 panel 的
尺度。关闭定点替换时，整片 hidden、K、V 与已登记输入生成的独立 CPU 参考
逐字节一致。下表比较替换后最终 hidden，与同一 probe 的 FP32 路径对照。

| 定点替换 | 最大逐行 relative L2 | 最大绝对误差 | 超限行数 |
| --- | ---: | ---: | ---: |
| 仅 K8，Q16 | 1.26257e-2 | 0.0364418 | 511/512 |
| 仅 V8，P16 | 1.60151e-3 | 0.00626135 | 481/512 |
| K8 + V8 | 1.26532e-2 | 0.0377021 | 511/512 |
| K16 + V16，Q16/P16 | **1.37104e-4** | **4.87328e-4** | **0/512** |

四种替换的 FP32 KV 输出均逐字节一致。该输入上 K8 和 V8 各自超过现有 hidden 门。
双 16 位组合通过本次离线筛查，仍需在设备上验证近似 softmax、读回缩放与全 block
累积误差。

## 双 16 位的 HMX 完成与读回

真机独立探针将两个 16 位操作数的四个字节平面组合映射到 `u8 × i8` micro kernel。
每组四次清零和读回，逐次从 VTCM 消费累加结果，使用已布置的合成输入核对整 tile 的
整数结果。QK 覆盖 1008 组，每组两次 inner tile。AV 覆盖 2016 组，每组一个 inner
tile，以便每个 V panel 单独恢复比例。每项预热一次，记录七次计时。

| 预排布输入的 HMX 探针 | 完成和读回 p50 |
| --- | ---: |
| QK | 1.279 ms |
| AV | 2.386 ms |
| 两项中位数之和 | **3.665 ms** |

3.665 ms 提供预排布、热 VTCM 条件下的预算依据。12 ms 的目标还要覆盖源数据量化和
排布、四平面合并、V panel 缩放、mask、softmax、归一化及输出交接。下一道验证为把
QK 先接入完整 T512 attention，核对误差与全链路计时，再接入分 panel 的整数 AV。

三个已登记的归档分别为 `source/t512-attention-norm-profile-20261214.tar.gz`、
`source/t512-attention-norm-device-20261214.tar.gz` 和
`source/t512-integer-attention-probe-20261214.tar.gz`。归档中的 `replay.py`
从仓库根运行并传入对应归档，复算计时与数值。无 profile 复算另需传入作为比较基线的
`t512-swiglu-recip-device-20261214.tar.gz`。
