# 路线工作流索引

先按实际 `route` 选择流程；build identity、调用契约和机器可读 acceptance contract 是判定依据。本文只索引仓库现有实现，不复制门值。

| 问题 | 主入口 | 契约/参考 | 相关测试 |
| --- | --- | --- | --- |
| Dynamic 正式 bundle 对 CPU reference 的近似精度与 K/V 精确性 | `tools/common/summarize.py` | `contracts/dynamic/acceptance.json`；说明见 `contracts/dynamic/acceptance.md` | `common.unit.test_summarize` |
| Fixed route 对 QNN evidence 的逐张量数值资格 | `tools/common/summarize.py`，以 fixed bundle identity 选择路线 | `contracts/fixed/qnn_aligned_acceptance.json`、`contracts/fixed/qnn_aligned_numeric.json`，以及 contract 指定的 `qnn-evidence/` archive | `common.unit.test_summarize`、`fixed.unit.test_qnn_evidence_use` |
| Fixed T512 candidate 对 manifest-bound CPU exact-code reference | `tools/fixed/compare_fixed_t512.py` | comparator 中的 canonical tensor metadata 与 reference `identity.json` | `fixed.unit.test_compare_fixed_t512` |
| Fixed reference 对归档 QNN final outputs 的误差统计 | `tools/fixed/compare_qnn_outputs.py` | `tools/fixed/run_qnn_reference.py`、`qnn_evidence_data.py` 及指定 QNN archive | `fixed.unit.test_qnn_evidence_use` |
| Fixed 候选首处分歧与逐节点差异 | `tools/fixed/locate_qnn_divergence.py` | final 与 boundary QNN archives；只报告实际归档覆盖的 tensor/position | `fixed.unit.test_locate_qnn_divergence` |
| Dynamic 的专项实验回放 | 仅当任务明确针对 AV16 归档时使用 `tools/dynamic/replay_av16.py` | 该脚本绑定特定 archive、build、输入和 device identity，不是通用 comparator | `dynamic.unit.test_replay_av16` |

## 常用验证

从仓库根目录运行；按改动/流程只选相关测试：

```bash
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest common.unit.test_summarize
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest fixed.unit.test_compare_fixed_t512
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest fixed.unit.test_qnn_evidence_use fixed.unit.test_locate_qnn_divergence
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest dynamic.unit.test_replay_av16
```

不要把专项 replay 的静态身份断言当成通用精度门。若所用模块名或测试已变更，以当前仓库文件和测试发现结果为准。

## 选流程提示

- 用户问“是否通过正式验收”时，使用正式 summarizer + 对应 acceptance contract；不要用实验 comparator 的局部结果代替。
- 用户问“逐码是否一致”时，选择 exact-code 工具及其 reference identity；不能以 relative L2 很小替代逐码通过。
- 用户问“为什么不同”时，先确认是否有同一调用/位置的有效中间边界，再用 node/cascade 诊断。只比较最终输出无法证明首处分歧节点。
- QNN evidence 的来源身份与其张量内容都需核实。模拟器边界张量不能称为真机中间输出；archive 完整性校验也不等于数值通过。
- 若目标属于 `common/`，确认不会把某一条路线的 reference 或 contract 应用于另一条路线。
