# 指标与分歧诊断

## 比较前的等价性

至少核对 route、build/source identity、输入和 reference 哈希、scene、位置范围、KV 初始状态及最终长度、tensor shape/layout、dtype、量化 scale/offset。状态不同、位置不同或量化编码不同的 tensor 不能直接按 code 相减。每个证据只覆盖它实际包含的场景和张量。

## 精确比较

- **逐字节相同**：适用于契约明确要求同一序列化表示的对象，例如动态路线的 K/V 结果；先验证文件长度、编码和状态长度。
- **逐码相同**：对齐 tensor layout 后比较 code 值，并报告 mismatch 数、总数、最大 code 差和首个不同 index。逐码相同不等于文件 bytes 相同（文件端序、元数据或布局仍可能不同）。
- 任一比较器若把 shape/length/hash/identity mismatch 报为错误，不能将其改写成“数值差异较小”。

## 解量化误差

只有比较双方共享同一合法 encoding 时，才把整数 code 映射为实值。仓库现有 QNN 行比较使用：

```text
real(code) = scale × (code + offset)
relative_L2 = ||real(actual) - real(reference)||₂ / ||real(reference)||₂
```

reference 范数为零时，按对应 comparator/contract 的定义使用 absolute L2；同时计算逐元素 `max_abs`。Dynamic 和 fixed 的门线、聚合粒度、required tensors 不相同，必须从各自的机器可读 contract 读取，不在 Skill 中复制常数。

报告契约要求的 worst/median、超限行数与 count；不要用全局平均掩盖个别 token、位置或 tensor 的失败。对码值误差、解量化误差和端到端输出误差分别标注单位，不能互换。

## Node 与 cascade

- **Node/forced-input**：每个运算的输入边界被替换为对应 QNN codes，适合判断该运算在给定输入下的局部偏差；不表示整条自由执行路径的首个错误。
- **Cascade/free-running**：从已绑定的起始输入自由运行，按图顺序找第一个 code 不同的已归档边界；能定位观测到的首个分歧，但不自动证明差异的根因。
- 任一所需边界缺档或 shape/layout 无法解析时，记录 `EVIDENCE_MISSING`/未判定。不得用 final output、其他位置或 CPU tensor 填充缺失边界。
- 先报观察（哪些值/位置不同），再报解释（可能机制）；模拟器、静态分析、经验拟合和临时探索要明确标注证据等级，不能写成设备事实或已裁定算法。

## 不能混为一谈的结论

- 数值逐码匹配 ≠ kernel 在所有输入上等价。
- kernel/reference 精度通过 ≠ 模型质量通过。
- 局部 kernel、节点或单 block 精度 ≠ 完整模型生成质量。
- 归档哈希、build identity 或 evidence verification 通过 ≠ acceptance 数值门通过。
- 输出更接近某个 reference ≠ 性能更好；性能比较需独立任务、同等条件和对应证据。
