# QNN 对齐数值基础设计

日期：2026-12-08。

## 目标

为本仓库建立独立可验证的 `qnn_aligned_fixed_a16_v1` 数值路线，为后续 DSP/HMX
实现提供唯一、机器可读且不依赖 QNN 运行时的参考语义。第一阶段只闭合编码、权重、
Linear 和 Block 边界，不修改当前动态 A16 默认实现，也不宣称取得 QNN 性能资格。

完成后必须能定位当前实现与冻结 QNN 证据的第一处分歧，并报告每个边界的 U16 码、
解码值、饱和计数和状态更新。

## 来源与身份

只接受兄弟仓库 `/home/maxin/Code/QNN/QCS8550_Decoder_Quant` 提交
`52aae82b78f806693c5601d2700bf591087a5c32` 中已提交的 Git 对象。不得读取该仓库未跟踪
文件、构建目录或 QNN SDK 产物。

方向依据固定为：

- `docs/plan/2026-12-04-qnn-aligned-replan.md`，SHA-256
  `0f1855ac796e2d40da4eb0f1074ce368228e84af1e1f968f387f1bf663cebc60`；
- `docs/plan/decisions/2026-12-04-qnn-aligned-replan-direction.md`，SHA-256
  `3444791799e0b6de9fe209cfdabc8713a55ea18689baa811f36dc4db227d7d28`；
- `docs/plan/decisions/2026-12-04-qnn-baseline-weight-encoding.md`，SHA-256
  `43b0db92cd20f2e8db38d13b977af58c9d4b5cdda65d6ba249eda9caccba7c03`。

场景编码输入固定为该提交中 C512、C4096 的 stateful/L0 四份编码 TSV。导入工具只能
通过 `git show <commit>:<path>` 读取，并记录源 blob ID、源字节 SHA-256 和规范化后
SHA-256。源 JSON override 只用于交叉核对，不作为第二套真值。

## 范围

本阶段包含：

1. QNN 逐输出通道 INT8 权重规则和当前权重差异审计；
2. QUInt16 固定仿射编码的量化、反量化、舍入、限幅和端点统计；
3. 编码表导入、规范化、结构检查和身份绑定；
4. 独立 fixed-A16 Linear 参考；
5. Block 量化边界清单、编码 KV 参考接口和逐边界 trace；
6. QNN 性能目标改为实现正确性、共同质量、完整调用性能三层资格。

本阶段不包含 QNN 图转换、SDK 调用、ONNX 改写、DSP/HMX kernel、设备采集、默认路线
切换、PPL 或整模型生成。

## 路线关系

当前动态 signed-A16、FP32 KV 路线继续由 `contracts/acceptance.json` 验收。新路线在
后续设备正式采集同时满足数值、共同质量和性能门以前不得替换默认实现。动态路线的
`2e-4` 和 FP32 KV 逐字节一致不能授予固定路线资格。

## 数值语义

### QUInt16

每个逻辑张量绑定有限正数 `scale` 和 `[-65535,0]` 内的整数 `offset`：

```text
real = scale * (code + offset)
unclamped = round_half_away_from_zero(real / scale - offset)
code = clamp(unclamped, 0, 65535)
```

参考分别报告低端饱和、高端饱和和非饱和数量。非有限输入不得产生部分输出。继承编码
必须解析到唯一根，缺根和继承环均为格式错误。舍入规则先作为待证策略实现；若冻结
QNN 向量不能复现，状态必须为 `ROUNDING_UNRESOLVED`，不得静默更换算法。

### 权重

权重为逐输出通道 signed INT8、zero-point 0、范围 `[-127,127]`。QNN 对齐码值按：

```text
q = round_half_away_from_zero((float64)weight * 127.0 / (float64)amax)
q = clamp(q, -127, 127)
```

全零行生成零 scale 和全零码，scale 以 FP32 存储。审计必须按投影报告 scale 差异、
码值差异、最大码差和差异数量，不直接覆盖当前 `weights.bin`。

### Linear

输入和输出均绑定 QUInt16 编码。参考将输入码中心化为 `code + input_offset`，用 INT64
计算点积，按明确单位加入 bias，以 FP64 形成独立逻辑实值，再量化为输出 U16。参考
同时导出 INT64 累加器、输出前实值、输出码和饱和统计。FP64 只是参考载体，不授权
设备实现使用 FP64；冻结向量证明需要逐步 FP32 或定点舍入时，另立版本化语义。

### Block 与 KV

机器契约列出 q/k/v/o/gate/up/down、RMSNorm、RoPE、QK、softmax、AV、残差、SwiGLU、
hidden 和 KV 的逻辑张量、shape、编码根和场景。允许边界标记 `unresolved`，但必须说明
证据缺口；任一 unresolved 边界使完整 Block 状态为 `NOT_READY`。

KV 参考采用编码码值和有效长度原子提交。成功时新增 K/V 与长度一起提交；失败时输出、
KV 和长度保持不变。本阶段不修改设备状态实现。

## 产物

- `contracts/qnn_aligned_numeric.json`：机器契约、来源身份、编码规则、场景、边界及三层资格；
- `contracts/qnn_aligned_numeric.md`：中文说明和限制；
- 导入器：只从固定 Git 对象生成规范化编码契约；
- 数值参考：QUInt16、QNN 权重、Linear 和 Block 边界参考；
- 审计器：比较当前资产、冻结 QNN 输出和独立参考，输出首处分歧及统计 TSV。

工具输出进入 `build/`。正式引用的外部向量必须登记到 `artifacts/manifest.sha256`，大型
设备输出不进入 Git。

## 完成条件

1. 四份编码 TSV 可重复生成逐字节相同的规范化 JSON；
2. 非法 scale/offset、重复张量、缺根、继承环和源哈希不符均 fail closed；
3. QUInt16 边界、半值、饱和和非有限输入测试通过；
4. QNN 权重量化规则由冻结样本验证，并产出当前权重差异报告；
5. Linear 参考由独立小矩阵 oracle 验证，覆盖非零 offset、正负权重、bias 和饱和；
6. Block 边界清单没有未登记张量，未解析边界明确得到 `NOT_READY`；
7. `contracts/qnn_target.json` 不再要求 QNN 共享动态路线精度和 FP32 KV 门；
8. `run_all.sh` 全部通过，当前动态路线输出和验收结论不变。

首轮不设置共同质量数值阈值。性能候选保持 `TARGET_PENDING`，直到相应场景同时取得
实现正确性和共同质量资格。

## 后续阶段

本规格之后依次建立 fixed-A16 Block 参考与 short 九点定位、DSP 正确性载体、HMX
Linear/Block 后端，以及三场景正式采集和默认路线晋级。每个阶段独立提交和验收，
不得跨过前一阶段的数值出口。
