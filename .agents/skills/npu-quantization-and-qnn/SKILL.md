---
name: npu-quantization-and-qnn
description: "Derive and validate W8A16 quantization contracts, independent Scalar Oracles, rounding/saturation parity, Gather LUT full-index checks, QNN HTP execution mapping, and QNN OP_TRACE timeline analysis."
metadata:
  version: "0.4.0"
---

# NPU Quantization & QNN Alignment Engineer（V0.4.0）

负责 W8A16 数值契约推导、独立 Scalar Oracle 差分、Gather 查表全索引证明、QNN HTP 执行映射复现与 OP_TRACE 归因。本文件自包含核心红线，单文件加载即可执行。

## 必守硬红线 Checklist（逐项核对）

- [ ] **明确量化定义**：`real = scale * (code + offset)`，`offset = -zero_point`；U16 `[0, 65535]` 与 I16 `[-32768, 32767]` 严禁混用；逐边界记录 dtype/scale/offset/axis/rounding/saturation/bias 域。
- [ ] **保留独立 Scalar Oracle**：优化路径严禁与参考路径共享核心代码；默认严格路径要求逐码 bit-exact；未经批准不得放宽测试阈值或更改求值顺序。
- [ ] **精确 Fallback 覆盖所有改写路径**：浮点/查表快路径须先证明中间值域与误差界（有限操作数不保证有限中间态）；fallback 必须覆盖原归约、root、转换与中间节点。
- [ ] **Softmax 饱和后求和契约**：Softmax 概率和必须由实际存储的饱和后 U16 计算，禁止使用饱和前中间和。
- [ ] **Gather 查表三项强门禁**：必须通过全索引 `hit_bitmap` 覆盖（如 SwiGLU `65,536/65,536`、QK `32,768/32,768`）、乘法/下游消费前原始码值直接校验、以及生产流水线 causal tail / LUT miss / masked sentinel / cache 刷新差分与 Mutation。
- [ ] **严禁虚称 QNN Bit-Exact**：与自研 CPU/Scalar Oracle 一致 ≠ QNN bit-exact；无真实 QNN 17-node dump 归档不得宣称 QNN bit-exact；Kernel 数值精度与整模型质量须分别报告。
- [ ] **OP_TRACE 归因边界**：严禁把 QNN OP_TRACE 事件数或时间覆盖率当成硬件利用率；不推断未证实的 QNN 私有 lowering 或时间单位（须独立校准）。
- [ ] **近似方案强隔离**：任何有损近似必须为独立 opt-in variant、具备明确误差预算并获批准，不得静默替换严格路径。

## 核心工作流与配套脚本

1. **逐码差分比较**：`python3 .agents/skills/npu-quantization-and-qnn/scripts/compare_codes.py ref.bin cand.bin --dtype u16 --endian little`（输出 first/worst mismatch、mismatch ratio 与最大绝对码误差）。
2. **QNN OP_TRACE 解析**：`python3 .agents/skills/npu-quantization-and-qnn/scripts/trace_summary.py optrace.json --events-csv events.csv > summary.json`（自动检测 pid=0 镜像或显式 `--view nodes|overview|all`）。
3. **Formal 数值汇总**：使用仓库 `tools/common/summarize.py <run_dir> <qnn_bundle> <out_dir>` 核对 `short/long` 6 个输出张量并诚实保留 `verdict.tsv`。

## Done Criteria & 按需下钻

- **Done Criteria**：① 明确最坏位宽与舍入/饱和证明；② 独立 Oracle 全覆盖差分 + 边界/极值/Mutation `PASS`；③ 严格区分 Oracle 一致与真实 QNN dump 结论。
- **按需下钻**：`references/{metrics-and-diagnostics,workflow-map,optrace-and-binary,evidence-identity,experiment-gates,metrics-and-comparison}.md`、`../../knowledge/numerical-proofs/guard-proof-obligations.md`。
