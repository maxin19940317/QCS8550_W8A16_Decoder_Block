# T512 三路线与未量化浮点参考的比较

## 范围和身份

这是同一层、同一份 Q3 校准 hidden、初始 KV 长度为 0、位置 0–511 的单次 prefill
数值比较，不是正式数值门或模型质量评估。输入 SHA-256 为
`f713db748fcdb14b9262952ec5fa2646626d8c883860fdb54355fde50fc2c189`；
模型 SHA-256 为
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。
模型为 BF16 权重，参考将其转换为 FP32 运算；不是原始 FP32 权重。

| 路线 | 数据与边界 |
| --- | --- |
| Dynamic | 已登记的 `t512-qnn-dynamic-diagnostic-20261211.tar.gz`，历史 `DECODER_BLOCK_PF_AB` profile 构建的 8 行块 arm 1；三个 arm 的 hidden 和 KV 逐字节一致。不是当前默认构建的重新采样。 |
| Native fixed | 新采集的 `t512-float-accuracy-fixed-20261216.tar.gz`，QK 整数重定标候选、AV 前缀和、投影整数重定标及 score LUT。输入使用已登记的 Q3 hidden 和 next；reset 为 0，prefill 提交至 512，next 提交至 513。 |
| 官方 QNN | 上述 diagnostic 归档中的 Q3 试构 smoke，prefill context 为 `1642466ebd0e48bb2447fc9eae8c96066f716a9fe29e9b4cde65ce935ff350ce`，`--perf none`。采集文件也附有 position 512 的 decode；仅取前 512 行，且与同 context 的 prefill-only optrace 输出逐字节一致。 |

三条路线的输入、权重或 context 及设备输出归档均按
[`artifacts/manifest.sha256`](../../../artifacts/manifest.sha256) 校验。Native fixed
归档 SHA-256 为 `f82766d0d2677ba017dd08cb8fb3f15319f39257c4079490bc9b5fef77b7bd42`，
当前存于 `build/t512-float-accuracy-fixed-20261216.tar.gz`；归档包含设备身份、
构建身份、输入摘要、原始结果和提交轨迹。设备时钟记录为 2025-01-07，不能据此判定
采集日期或不同归档的先后顺序。

## 方法

共同参考是原始模型第 12 层的未量化 NumPy 单层计算：FP32 RMSNorm、投影与 bias、
RoPE、因果 attention、SwiGLU 和残差；RoPE 角度以 FP64 计算后转 FP32。
输出包含 hidden `[512,896]` 和 RoPE 后 K、V `[512,2,64]`。参考代码及其 SHA
收录于下列分析归档，并与 QNN 构建记录中的参考源码和来源提交核对。
另一份共享 RMSNorm 辅助函数的 NumPy 全序列实现与参考 hidden 的相对 L2 为
`2.721103154154197e-08`；位置 0、1、63、511 的 sequence/step hidden、K、V
最大绝对差均不超过 `2.384185791015625e-06`。这不是完全独立的实现验证。

U16 输出按各自完整精度 `scale * (code + offset)` 反量化，Dynamic 输出直接使用
FP32。QNN 与 native fixed 的 K、V 编码相同，但 hidden 编码不同：

| 张量 | QNN scale / offset | Native fixed scale / offset |
| --- | --- | --- |
| hidden | `0.033512067049741745` / `-3848` | `0.026809655129909515` / `-3848` |
| K | `0.0004804637865163386` / `-30388` | 同左 |
| V | `0.00017038088117260486` / `-34393` | 同左 |

QNN 编码来自其已归档 graph，graph 与 context 的摘要通过已登记 smoke 构建记录绑定；
fixed 编码来自已登记的 fixed profile。每个 token 取该张量所有通道或两个 KV head
及其维度上的最大绝对误差，然后对 512 个值求中位数、P95 和最大值；P95 使用线性
插值。位置从 0 开始，hidden 格式为 `(token, channel)`，K/V 为
`(token, head, dim)`，并列最大值取展平后的首个位置。

## 结果

本口径下逐 token 最大值的最大值与整个张量逐元素 max-abs 数值相同。

| 路线 | 张量 | 逐 token 中位数 | P95 | 最大值 / 元素 max-abs | 最大误差位置 |
| --- | --- | ---: | ---: | ---: | --- |
| Dynamic | hidden | 0.017336 | 0.032744 | 0.044958 | (341, 490) |
| Dynamic | K | 0.026408 | 0.040426 | 0.066559 | (89, 1, 57) |
| Dynamic | V | 0.018667 | 0.025932 | 0.038403 | (10, 0, 43) |
| Native fixed | hidden | 0.058379 | 0.122206 | 0.208422 | (367, 490) |
| Native fixed | K | 0.076822 | 0.107199 | 0.143999 | (275, 0, 51) |
| Native fixed | V | 0.066861 | 0.088330 | 0.129630 | (20, 0, 43) |
| 官方 QNN | hidden | 0.059191 | 0.119676 | 0.215124 | (367, 490) |
| 官方 QNN | K | 0.076822 | 0.106982 | 0.143999 | (275, 0, 51) |
| 官方 QNN | V | 0.066861 | 0.087610 | 0.129630 | (20, 0, 43) |

在这一校准样本上，历史 Dynamic 构建的三个张量的各项统计均小于另外两路线。
这不意味着其他输入也如此，也不解释误差来自哪一节点。

## 复核材料与限制

`build/t512-float-accuracy-analysis-20261216.tar.gz` 包含完整逐 token 数据、
汇总 JSON、比较脚本、两份参考源文件及运行日志；其 SHA-256 为
`5a5ae6f9db0c137a434c1f78d343a0d45b7b39065126d50ed1692350aef64c0d`，已登记
manifest。脚本校验归档和输入、张量尺寸、有限性、编码及提交长度；两次执行的汇总
JSON 逐字节一致。统计函数另用已知线性 P95、最大位置、错误尺寸和非有限值验证。
分析需 NumPy；脚本中的本机路径需适配其他工作区，且不会覆盖已有输出目录。

这是一份用于图校准的输入，不是独立评估集。QNN 与 fixed 使用的试构 hidden 编码不同，
官方 Q3 prefill 数值门仍为 `Q3_PENDING`；本比较没有定义或判定通过阈值，也不声称
对齐了当前默认 Dynamic 构建或完整模型质量。
