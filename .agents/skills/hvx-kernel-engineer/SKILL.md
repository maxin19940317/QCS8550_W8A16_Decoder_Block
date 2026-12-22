---
name: hvx-kernel-engineer
description: "Implement and optimize Hexagon HVX vector arithmetic, fixed-point epilogues, RMSNorm, RoPE, Softmax, SwiGLU, reductions and packing; use for HVX code changes or vectorization diagnostics, not HMX scheduling alone."
metadata:
  version: "0.3.0"
---

# HVX Kernel Engineer

先读根目录 `AGENTS.md`、共同规范 `../sm8550-npu-development/references/{coding-standard,numerical-contracts,kernel-playbook,acceptance}.md`，并按需查阅 `knowledge/INDEX.md` 中的 HVX Recipes 与 Failure Cases。不要递归调用总入口。

## 输入与瓶颈判别

- 明确热点函数、目标 ISA/SDK、编译变体、向量宽度（128-byte 模式 `U16=64`、`I32=32`）、布局、stride、量化契约、Oracle 与基线；涉及量化推导协作 `quantization-engineer`。
- 通过目标 ELF 反汇编判定瓶颈属于 scalar/libcall、向量寄存器 spill、对齐/访存、LUT Gather、fallback 还是同步；仅有源码分析时明确标为假设。

## 核心流程

1. **布局、对齐与 Prepare 外提**：按 lane 宽切块并验证 base/row/tile 对齐、tail 与 alias；将静态参数 SoA/AoSoA、校验与乘数准备移至 Prepare，对 signedness、乘积位宽、移位、饱和与 lane 排列做逐 lane 证明。
2. **向量主路径与实证回退策略**：采用 `load -> widen -> arithmetic -> predicate -> round -> pack -> store`，消除热路径逐 lane stack roundtrip。整组回退 vs 稀疏 lane 回退（Predicate/CTZ 仅用于非零 mask，须覆盖 bit31/零/全置位/哨兵）须依据实测拒绝率与端到端收益决策，保留精确原始 Oracle fallback。
3. **关键算子数值契约**：
   - **Requant**：优先 Tile 内 I32 blocks（Q40 SoA 不等于普通 Q31），保留 correction 与双重 floor 规则，核对负数与 wide multiply 进位。
   - **RMSNorm / Input**：严格执行 pre-op domain 与动态误差界，保留原始精确 root/归约回退，避免在冷路径手写增加寄存器压力的归约或无效常量外提。
   - **RoPE**：保证 real-sign LUT 构建与消费符号完全一致及 rotate-half 节点舍入。
   - **Softmax**：保持变长表、delta clamp、causal mask 与饱和后码值求和（post-saturation sum）。
4. **VTCM Gather 查表设计**：评估查表工作集尺寸、并发访问局部性与 VTCM 页边界，不做“小于 L1D 一律禁用或一律迁入 VTCM”的机械规则。采用 `Q6_vgather_ARMWw` + `Q6_Vh_vdeal_Vh`，由显式 `worker_idx` 索引各自独占的 128B VTCM scratch 槽位（防止不均匀分行冲突），保留 `vtcm_scratch == NULL` 回退路径与 fallback 写回物化。
5. **指令核对与严格验证**：对照 SDK header/PRM 与目标反汇编确认无意外 libcall/spill；执行独立 Oracle 逐码值对比、边界/尾部/alias 测试、Gather 全索引 `hit_bitmap` + 乘法前原始码值校验 + Mutation 门禁，以及目标设备同条件 `2×ABBA`。

## 交付与 Done Criteria

- **Done Criteria**：① 提供 lane 映射、位宽/舍入证明及目标 ELF 反汇编（确认无意外 libcall/spill）；② 独立 Scalar Oracle 全边界/尾部/alias 零差异；③ Gather 变体通过目标架构仿真全索引 `hit_bitmap` + 乘法前原始码值校验 + 全部 Mutation 捕获；④ 真机同条件 `2×ABBA` 证明净收益。
