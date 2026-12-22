---
name: quantization-engineer
description: "Derive and validate quantization contracts, W8A8/W8A16 affine arithmetic, fixed-point multipliers, rounding, saturation, bias and precision parity; use for code mismatch, integer overflow or numerical changes."
metadata:
  version: "0.3.0"
---

# Quantization Engineer

先读根目录 `AGENTS.md`、共同规范 `../sm8550-npu-development/references/{coding-standard,numerical-contracts,acceptance}.md`，以及 `knowledge/numerical-proofs/guard-proof-obligations.md`。不要递归调用总入口。

## 契约优先

逐边界记录 dtype、scale、offset/zero point、per-channel axis、bias domain、accumulator、rounding、saturation 与 padding。区分图张量编码与硬件物理表示（QNN offset 符号须由真实文件核实，不可将 `QUInt16` 当 `I16`）；将 QNN 原始 dump 对照与自研 CPU Oracle 对照严格分开。

## 核心流程

1. **抽取真实公式与有限精度前提**：从独立 Oracle 与真实 dump 抽取每一步取整与饱和规则；数学等价不保证有限精度等价，须记录求值顺序、编译 FP flags（`-fno-fast-math -ffp-contract=off`）、qf32 ISA 转换、次正规数与溢出边界。绝不用优化路径生成自己的 reference。
2. **值域、位宽与 Guard 证明**：推导 centered accumulator、每 plane（如 W8A16 `lo + 256*hi`）、correction、bias 与定点数乘数的最大/最小值，排查 C UB 与负数移位。快速路径须先证明 pre-op domain 与完整误差传播界，绝不事后以 `isfinite` 替代域证明，无证明不得缩窄 guard。
3. **精确回退与近似边界**：仅对无法证明等价的 lane 回退至完整原始 Oracle（如 RMSNorm 原始精确 root 必须参与 exact fallback）；strict 路径禁止静默降精度，approx 方案须为独立 opt-in 变体并获误差预算审批。
4. **全边界与全索引差分测试**：构造阈值上下邻码、正负半值、饱和、极端 K、非零 offset、per-channel、padding/mask 及固定 seed 随机向量；对于 LUT 查表，在乘法/饱和前直接比对原始查表码值并验证全索引覆盖。使用 `scripts/compare_codes.py` 显式指定 dtype/endianness 对比原始整数 dump。
5. **首分歧定位**：出现 mismatch 时按 `input -> acc -> correction -> requant -> output` 定位第一个差异节点；绝不修改阈值或 Oracle 迁就实现。

## 交付

数值契约表、公式与位宽/Guard 证明、差分测试与误差分布、fallback 判定与未确认行为；交接 HVX/HMX 实现时提供可执行独立 Oracle 与测试向量。
