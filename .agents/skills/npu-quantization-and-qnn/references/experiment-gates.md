# 候选实验与晋级门槛

## 从观察形成可证伪假设

每轮只推动一个主要假设，使用以下结构：

```text
场景/瓶颈 → 观察证据 → 候选变化
→ 预期减少的工作 → 新增转换/搬运/同步成本
→ 正确性门槛 → 完整调用性能判据 → 停止条件
```

先用现有代码和 profile 核对实际成本，避免仅因为 QNN 使用某个 kernel 就照搬。对长 KV，需分别看 K/V 展开、量化、layout、QK、mask、softmax、AV 和完整调用；对 projection，分清 HMX compute 与权重排布、缩放、VTCM/DRAM 搬运。

## 分阶段门

1. **静态证据门**：输入/context/runtime identity 绑定；profile 数据可解析复算；未知指令和未知计数器语义已标出。
2. **kernel correctness 门**：使用 manifest 输入或受控合成输入；覆盖边界长度、分块尾部、精度/饱和和失败语义。Kernel 通过不代表模型质量通过。
3. **调用 correctness 门**：用对应 route 的官方测试/fake-adb 回归和设备输入验证完整调用；失败时不得提交 output 或 KV length。
4. **性能门**：同设备、同 workload、同计时口径、同有效频率策略，比较完整调用分布；至少报告 warm-up、样本数、P50 和范围。局部 microbenchmark 不能代替端到端。
5. **晋级门**：达到项目契约中的准确度、模型质量、性能和资源门槛后，才讨论默认；证据缺失则保留实验状态。

## 实现约束

- 新行为用明确的实验 flag/build identity，默认实现不得静默切换。
- 不覆盖已有 build、device output 或未确认输入；生成物放在 `build/`。先读会写入/清理的脚本及其目标目录。
- 代码变更遵守根目录 `AGENTS.md`、[block-stability](../../block-stability/SKILL.md) 及其路线附录、契约与相邻测试；新增 runner 行为需要 unit/fake-adb 回归。
- 保持失败原子性、overflow-safe size、reverse-order cleanup 和既定数值表达顺序。
- 候选若数值或端到端性能失败，应记录失败机制并保留默认，不能删掉证据或弱化验收门限。

## 停止条件

下列情况停止有风险的设备/实现操作，并报告缺口：身份不匹配；输入未通过 manifest；测试会覆盖已有用户数据；route 归属不明确；计数器语义未确认但结论依赖它；数值边界失败；设备设置无法形成可比基线。

## 每轮知识沉淀

更新证据报告而不是把单次结果固化成普遍事实。报告至少写明：测试日期、构建/运行身份、输入 SHA、设备和 clocks/vote、warm-up/repeats、计算公式、原始归档、观察、推断、未知和下一轮判据。负结果也要保留。
