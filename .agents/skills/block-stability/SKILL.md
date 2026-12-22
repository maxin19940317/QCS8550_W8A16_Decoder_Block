---
name: block-stability
description: "Repository-workflow SOP for decoder-block route-specific build switches and dynamic_a16_v1 vs qnn_aligned_fixed_a16_v1 parameter appendices. For general SM8550 runtime lifecycle, TSan, stack audit, or code review, prefer npu-runtime-engineer / npu-verification-engineer / npu-code-reviewer. Not for performance hypotheses or numerical verdicts."
---

# Decoder Block 路线稳定性操作规程

本 Skill 覆盖两条路线的实施、调试、审查、验证与报告。路线差异由参数层承载：先判定 route，再读对应附录。

- `dynamic_a16_v1` → [references/route-dynamic.md](references/route-dynamic.md)
- `qnn_aligned_fixed_a16_v1` → [references/route-fixed.md](references/route-fixed.md)

## 触发后先分流

1. 将任务分类为 `实施`、`调试`、`审查`、`验证` 或 `规划`，遵循用户要求的操作类型；审查或规划任务不得擅自改代码。
2. 判定 route：
   - 只涉及 `src/dynamic/`、`tools/dynamic/`、`tests/dynamic/`、`contracts/dynamic/`、`docs/dynamic/` → dynamic。
   - 只涉及 `src/fixed/`、`tools/fixed/`、`tests/fixed/`、`contracts/fixed/`、`docs/fixed/` → fixed。
   - 涉及 `src/common/`、`tools/common/`、`tests/common/`、`contracts/common/` 或 `scripts/build.sh` → 先查两条路线的调用方，按受影响路线读**两份**附录。
   - 路线或共享影响无法确认时，先查调用链与契约；仍不明确则停止并报告不确定点。
3. 读取 [AGENTS.md](../../../AGENTS.md) 与目标直接相关的实现、测试、契约、证据报告。仓库硬约束和机器可读契约优先于本 Skill；发现冲突时停止扩展结论并报告。
4. 任务同时涉及性能假设、上限估算或晋级判定时，另遵守 [block-optimization](../block-optimization/SKILL.md)；涉及数值对比判定时另遵守 [numerical-accuracy-comparison](../numerical-accuracy-comparison/SKILL.md)。

## 每次变更前执行

1. 运行 `git status --short --branch`。记录并保留已有修改、未跟踪文件和生成数据；不得 reset、checkout、清理或覆盖非本任务文件。工作区存在并发修改时，先确认本任务范围与其不冲突。
2. 对照相关源代码与最近邻测试，确认当前行为和真实调用链；不要只凭文件名、注释或单个通过测试推断语义。
3. 写出本任务的：
   - 目标行为及不应改变的行为；
   - 涉及的失败路径和提交边界；
   - 最小验证命令及通过判据。
4. 实施时只改目标所需范围。新增或修复行为时，补充一个在缺陷存在时会失败的回归测试。

## 跨路线保护规则

以下规则对两条路线都成立，具体参数见路线附录。

- **失败不提交。** DSP 失败不得提交输出或推进 KV 长度。Host 只有在 transport、响应信封和输出有限性检查都通过后才能提交 staging 输出。不得削弱这些失败保证。
- **不静默切换实现。** 候选必须由显式构建开关启用；构建失败或测试失败不能成为改变默认实现的理由。
- **生成物只写 `build/`。** 运行会写入或删除文件的命令前，检查其精确目标；目标含已有数据时不得覆盖或清理。
- **构建身份必须完整。** 每次构建重写 `build-identity.txt`（route、flags、源码与产物 SHA-256）。跨次比较前核对 route 与 flags；`run_device.py` 会拒绝与 `build-identity.txt` 哈希不一致的 host/skel 配对。
- **构建隔离。** 改动任一路线时，必须确认另一条路线的默认构建产物未变；fixed 侧改动还要用 `tools/common/compare_disassembly.py` 验证 dynamic 默认构建的反汇编逐字节一致。该检查不在 `scripts/build.sh` 内，必须显式执行。
- **不跨路线复用门线。** 两条路线的验收基准不同：dynamic 对自身 CPU 参考要求逐字节一致，fixed 对 QNN 真机输出按容差判定且不要求逐码一致。门值一律从对应路线的契约读取。
- **kernel 精度不等于模型质量。** 不得把 kernel accuracy 说成 model quality。

## 按改动选择验证

从仓库根目录运行 Python 模块：

```bash
PYTHONPATH=tools/common:tools/dynamic:tools/fixed:tests python3 -m unittest <模块名>
```

按改动类型选择对应验证，详见路线附录的「测试选择」表。多个类别受影响时合并执行。通用对应关系：

| 变更 | 必须选择的验证 |
| --- | --- |
| `scripts/build.sh`、构建开关或构建契约 | `common.test_build_contract`；涉及默认配置时加 `dynamic.test_default_configuration`；涉及反汇编隔离时加 `common.unit.test_compare_disassembly` |
| 仓库布局、路径归属 | `common.test_repository_layout` |
| DSP kernel、调度、并行或数值逻辑 | 被改 kernel 的直接测试；没有直接测试时新增回归测试或说明无法验证的原因 |
| Host RPC staging、响应信封、失败提交语义 | 对应路线的 integration 用例 |
| runner、传输选择、输出收集、失败处理 | 对应路线的 `fake_adb` 用例 |
| 验收契约、设备结果、性能报告 | 核对对应路线契约、build identity、输入/输出哈希；使用仓库的 bundle、summary、evidence 验证工具 |

不要用 `tests/run_all.sh` 代替单路线专项测试：该脚本同时运行两条路线的测试，且包含测试目录清理操作。执行 shell 测试前先读脚本并检查副作用。

## 需要升级验证时

按以下条件升级，不要无差别运行所有测试：

1. 修改 DSP/Host 生产代码、公共头文件或构建脚本时，若环境具备 Hexagon SDK/NDK，使用一个全新且确认不存在的目录执行默认构建：`bash scripts/build.sh build/<全新目录>`。
2. 构建通过后，检查 `build-identity.txt` 的 route、flags、源码身份，并确认 stack audit 通过。默认构建不得包含 reference 或实验开关。
3. 若请求设备验证，先核实输入与 `artifacts/manifest.sha256` 匹配、build identity 完整，并显式指定 `--transport`；任一前置条件不满足就停止设备运行并说明原因。
4. 设备性能或正式验收结论必须通过对应路线的 acceptance 契约并有完整归档与身份绑定。smoke、模拟器结果或局部 kernel 测试不能替代 formal 设备结论。
5. 任一测试失败时先定位、修复并重跑相关验证。不得靠跳过失败项、切到 reference、放宽阈值或改验收门线制造通过；验收门线变更必须同步更新说明并提供依据。
6. SDK、设备或外部输入缺失时，将相应验证标为“未运行”，说明具体缺失项和验证缺口；不得把较低层级测试当作替代证据。

## 停止条件

遇到以下任一情况，停止有风险的操作，保留现场并报告：

- 任务的路线归属或 shared-code 影响无法确定；
- 用户已有修改与目标冲突，或命令将覆盖/删除未确认的数据；
- 当前实现、测试和契约互相矛盾；
- 关键验证失败且尚未定位，或必要依赖/设备/输入缺失；
- 构建身份、route、哈希或设备证据不匹配；
- 改动会改变另一条路线的默认产物而未验证隔离。

## 完成前检查并按格式报告

结束前逐项确认：

1. 实际改动没有越出用户要求和判定路线范围；相关失败语义和默认实现保持不变。
2. 运行了所选测试，或明确标出未运行项及原因；没有把未验证说成通过。
3. 另一条路线的默认产物未被改变，或已显式验证隔离。
4. 结论限定在实际覆盖的路径和证据范围内。

最终报告使用以下字段：

- `路线`：dynamic / fixed / 两者，以及受影响行为。
- `改动/发现`：实际变更或审查结论。
- `验证`：执行的命令及结果。
- `未验证/阻塞`：未运行的检查、原因和留下的风险；没有则写“无”。
- `结论边界`：说明不能从本次验证推出的设备、性能或模型质量结论。
