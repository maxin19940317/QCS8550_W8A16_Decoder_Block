---
name: numerical-accuracy-comparison
description: "Repository-workflow SOP for running dynamic/fixed route output comparison scripts against archived CPU references or QNN evidence bundles. For deriving fixed-point quantization contracts, rounding proofs, or HVX/HMX numerical guards, prefer quantization-engineer. Not for performance profiling or model-quality claims."
---

# 数值精度对比

## 职责与边界

本 Skill 负责规划、执行和解释 decoder block 的数值对比。覆盖：

- `dynamic_a16_v1` 的 CPU reference 精度验收与 K/V 精确性检查；
- `qnn_aligned_fixed_a16_v1` 对 QNN evidence 的数值资格检查；
- fixed 路线的逐码精确比较，以及 QNN 边界张量的逐节点/级联分歧定位。

本 Skill 不定义或放宽验收门线，不修改算术实现，不把 kernel 数值匹配等同于模型质量，也不把局部张量或单个 block 的结果外推为完整模型结论。性能、profile 和硬件资源归因不属于本 Skill；若任务同时涉及实现变更，遵守 [block-stability](../block-stability/SKILL.md)，性能优化另遵守 [block-optimization](../block-optimization/SKILL.md)。官方 QNN 执行映射问题另见 [qnn-htp-replication](../qnn-htp-replication/SKILL.md)。归档与报告对账、manifest 登记另见 [evidence-and-archival](../evidence-and-archival/SKILL.md)。

## 执行流程

1. **分类**：确定 route、场景、输入/状态语义，以及目标是逐字节/逐码相等、容差验收、方案相对比较，还是定位首处分歧。信息不足时先查 build identity、调用契约和测试，不混合路线。
2. **按需加载**：按 [路线工作流索引](references/workflow-map.md) 找到现有比较器、契约和最近邻测试；按 [指标与诊断说明](references/metrics-and-diagnostics.md) 确认统计口径。不要一次读取所有历史证据。
3. **绑定比较对象**：核实 actual/reference 的来源、SHA-256、build/source identity、scene、状态长度、张量名称/shape/layout、dtype 及量化 scale/offset。设备输入和证据文件必须符合 `artifacts/manifest.sha256`。身份或张量语义不匹配时停止判定。
4. **选用既有确定性工具**：优先用仓库 comparator、summarizer 和 contract 计算指标。比较前检查输出路径；生成物只写 `build/`，目标已存在时不覆盖。不得用手工摘录、抽样或替代 reference 伪造完整结论。
5. **解释差异**：区分终端输出差异与中间节点差异。只有在有效边界证据存在时才报告节点归因；缺失边界标记为缺失，不用邻近节点或另一个 reference 补齐。
6. **复核并报告**：运行覆盖所选比较器的最小测试；按当前机器可读契约判门。报告 reference 与候选身份、场景/张量、指标和单位、门线来源、通过/失败/未判定项，以及结论边界。

## 判断交给模型还是代码

- **交给代码**：哈希和身份校验、文件/张量长度与布局检查、逐码/逐字节比较、误差统计、契约阈值判定、TSV/JSON 解析。复用现有工具，不凭语言模型估算数字。
- **交给模型**：选择适用的比较类别、检查比较条件是否等价、决定下一项诊断实验，并基于有证据的差异提出有限度的解释。
- 若工具失败、reference 缺失、身份不匹配、张量未覆盖或出现非有限值，明确报错/未判定；不得静默降级到较弱指标或生成 success-shaped 结果。

## 验收原则

- 精确比较与近似比较是不同判定：精确比较按对应工具/契约要求的 bytes 或 codes；近似比较使用对应 route 的正式 contract。不得自行复用另一条路线的阈值。
- 先检查 shape、长度、encoding、位置与状态提交长度，再解释数值误差。
- 同时报出契约要求的最坏值/超限数量；不能只给平均值或挑选有利样本。
- “对 reference 通过”仅说明本次张量、场景、身份及门线范围内的结果；不能推出模型质量、其他场景、设备性能或未测节点正确。

## 交付格式

- **范围**：route、场景、比较类别、张量和样本范围。
- **身份**：actual/reference、build/source、输入/证据的哈希绑定情况。
- **方法与门线**：使用的工具、误差口径、当前 contract 与阈值来源。
- **结果**：逐张量/逐场景的计数、最坏差异、超限项或首处分歧。
- **未判定与限制**：缺失证据、未运行检查及不可外推的结论。
