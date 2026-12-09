# QNN 对齐阶段 2：原始证据归档与分歧定位实施计划

日期：2026-12-08

规格：`docs/fixed/specs/2026-12-08-qnn-aligned-numeric-foundation-design.md` §3、§8、§10 阶段 2。
前置：阶段 1 已合入 `main`（`0d7d27a`）。

## 目标

把 QNN 原始证据归档并登记，用它裁定权重、常量和激活舍入，定位固定编码参考与 QNN
的第一处分歧。本阶段不实现 DSP kernel，不修改动态路线，不冻结性能目标。T512 仍无
编码表，不在范围内。

## 编写计划时的盘点结果（初步，未归档，不作结论）

2026-12-08 只读检查兄弟仓库 `QCS8550_Decoder_Quant` 的 `build/qnn-phase0/`。这些数字
来自一次性探查脚本，须由本阶段工具重新得出后才能引用。

| 材料 | 位置（相对 `build/qnn-phase0/`） | 与已提交身份的关系 |
| --- | --- | --- |
| 图与全部 18 个常量 | `p03c/graphs/<c512\|c4096>_<stateful\|l0>/graph.bin`（tar）、`graph_net.json` | 与 `p03c/graphs/identity.txt` 一致；该清单的哈希记在已提交的 formal `freeze.txt` |
| 真机最终输出 | `p03c-host/formal-d2/<P1\|P2>/sequence/process1/out/rep0.*.u16` | `hidden_out` 与已提交 `rep-outputs.sha256` 一致 |
| 输入与 long 初始 KV | `p03c-host/formal-freeze-8d61092/` | `hidden_P1/P2.f32`、`initial_P2.k/v.u16` 与已提交 `freeze.txt` 一致 |

初步比对：

1. QNN 七个投影的权重码值和逐行 scale 与阶段 1 候选完全相同（码值差异 0，scale
   差异 0）。四张图的常量字节相同。
2. gamma 与 k、v bias 码值与候选相同，`q_bias` 差 1 个码值；scale 有 FP32 级差异。
   `rope_sign` 实际是 ±0.99998 而非 ±1，`attention_scale` 是 0.12499999997。
3. QNN 与本仓库用同一份输入（两个 hidden 哈希等于清单 `hidden_short.f32`、
   `hidden_long.f32`）。阶段 1 报告“输入是否同一份数据尚未核对”一句应更新。
4. QNN 的 long 初始 KV 是 FP32 参考 K/V 按 `k_out`、`v_out` 编码量化的结果（逐码值
   相同），不是 QNN 逐步生成的。`past_k` 布局为 `[kv][D][C]`，`past_v` 为
   `[kv][C][D]`。第 0 行与阶段 1 默认前缀最大码差：K 为 2，V 为 4。
5. 阶段 1 参考（候选常量、自生成前缀）对真机 `hidden_out` 的逐位置相对 L2，默认策略
   下 short 中位 1.46e-3、最大 6.72e-3，long 中位 4.81e-3、最大 1.21e-2。
6. 现有材料里没有找到逐边界中间张量。

结论：权重、常量、最终输出和初始 KV 不需要新的设备采集；需要新采集的只有中间边界
张量。

## 需要先批准的事项

1. 规格 §2 禁止把兄弟仓库 `build/` 当作冻结依据。本阶段增补一条例外：文件的 SHA-256
   能经已提交身份逐级核对的，可以打包成 `qnn-evidence/` 归档；核对不上的一律不收。
2. Task 5 的中间张量需要在兄弟工程运行 QNN。先用 x86 HTP 模拟器；只有 x86 与真机
   输出不一致时才提出设备采集，届时另行申请。

## 全局约束

- 本仓库不增加 QNN 转换或运行流程；打包工具只读取已有文件。
- `tests/run_all.sh` 不依赖兄弟仓库、归档文件、模型或设备。
- 归档保存在 `/home/maxin/Code/QNN/QCS8550_evidence/`，并在另一介质留一份备份。
- 任何裁定都以归档内容为输入，不直接读兄弟仓库。
- 单测命令同阶段 1；每个任务单独提交。

---

## Task 1：来源例外与归档格式

**文件：** 规格 §2、§3；`tools/fixed/qnn_evidence.py`、`tests/fixed/unit/test_qnn_evidence.py`；
`contracts/dynamic/acceptance.md`。

- [ ] 规格写入批准事项 1，列出身份链：已提交 `freeze.txt` / `rep-outputs.sha256` /
  `graph-identity.txt` → 清单文件 → 载荷。
- [ ] `metadata.json` 增加 `identity_chain`：每个载荷给出已提交文件路径、其 SHA-256
  和匹配行。校验器核对链条自洽；缺链即拒绝。
- [ ] 增加图常量记录所需字段：逐张量 scale/offset、`axis` 与逐行 scale 文件；KV
  张量记录布局字符串。
- [ ] `graph_id`、`graph_version` 必须是非空字符串；一个归档可含多张图，改为
  `graphs: [{id, file, sha256}]`，每个张量记录所属图。
- [ ] 先写拒绝用例，再实现。提交 `feat: bind QNN evidence to committed identities`。

## Task 2：打包现有材料

**文件：** 新增 `tools/fixed/pack_qnn_evidence.py`、`tests/fixed/unit/test_pack_qnn_evidence.py`。

**接口：** `python3 tools/fixed/pack_qnn_evidence.py SIBLING_REPO OUTPUT.tar.gz`

- [ ] 已提交身份一律用 `git show 52aae82b...:<path>` 读取（formal 记录所在提交）；
  载荷逐个核对后写入，任一不符则整体失败且不留归档。
- [ ] 内容：四张图的 18 个常量与 `graph_net.json`；P1、P2 `sequence` 单元 `rep0` 的
  `hidden_out`、`k_out`、`v_out`、`cos`、`sin`；`initial_P2.k/v.u16`。
- [ ] 归档字节可复现（固定顺序、归零时间戳，沿用 `evidence.py` 的写法）。
- [ ] 单测用临时 Git 仓库和合成文件，覆盖哈希不符、缺文件、已存在归档不覆盖。
- [ ] 真实运行，`qnn_evidence.py verify` 通过后登记 `qnn-evidence/<文件名>` 到清单。
- [ ] 提交 `feat: pack committed-identity QNN evidence`。归档备份由负责人完成并记录。

## Task 3：用归档裁定权重、常量和 RoPE 输入

**文件：** 新增 `tools/fixed/adjudicate_qnn_constants.py` 及测试；`contracts/fixed/qnn_aligned_numeric.json`
（经导入器）；`docs/fixed/evidence/qnn-evidence-adjudication.md`。

- [ ] 逐投影比较归档权重与 `weights_candidate.bin`；全部相同时把权重状态记为
  `QUALIFIED_BY_EVIDENCE`（附归档哈希），否则保持原状态并列出差异。
- [ ] 常量改用归档的码值和编码，状态逐项记录；`q_bias` 的 1 个码值差异单独分析是
  scale 精度还是舍入模式造成。
- [ ] 用归档 `cos`、`sin` 码值核对假设 `rope_cos_sin_repeated_halves`，四种策略分别
  报告差异数。
- [ ] 参考实现增加 `--constants evidence`，从归档读取常量；候选路径保留作对照。
- [ ] 提交 `feat: qualify weights and constants from QNN evidence`。

## Task 4：最终输出与 K/V 对照

**文件：** 新增 `tools/fixed/compare_qnn_outputs.py` 及测试；修改 `tools/fixed/run_qnn_reference.py`。

- [ ] long 场景增加 `--prefix evidence`：直接用归档的 `initial_P2`（按事实 4 的布局
  转换，只取前 3968 行）。
- [ ] 逐位置比较 `k_out`、`v_out` 码值。它们只依赖当前输入，是前半段
  （RMSNorm、投影、Bias Add、RoPE）的直接证据。
- [ ] 逐位置比较 `hidden_out`：码值相同比例、最大码差、相对 L2；四种策略并列。
- [ ] 只报告，不设门；不用“命中最多”自动选定策略。
- [ ] 报告写入裁定文档，同时更新阶段 1 报告中关于输入身份的句子。
- [ ] 提交 `feat: compare the QNN reference with device outputs`。

## Task 5：取得中间边界张量

在兄弟工程执行，本仓库只给出采集要求并接收归档。

- [ ] 位置固定为：short 0、1、2、83、207、498；long 3968、4065。
- [ ] 张量为契约 `graphs` 中该图的全部节点输出，加 `k_expand`、`v_expand` 的 U8
  转换结果。
- [ ] x86 HTP 模拟器按冻结 context 与归档输入单步运行，打开中间输出。
- [ ] 门槛：x86 的 `hidden_out`、`k_out`、`v_out` 必须与真机归档逐字节一致，才能把
  x86 中间张量当作证据。任一不一致时停止，改为申请设备采集。
- [ ] 产物按 Task 1 格式打第二个归档并登记；兄弟工程的采集脚本与记录须先提交，
  使身份链可核对。
- [ ] 本仓库提交 `docs: register QNN boundary evidence`。

## Task 6：逐节点裁定与首处分歧定位

**文件：** 新增 `tools/fixed/locate_qnn_divergence.py` 及测试；`tools/fixed/qnn_fixed/block.hpp`
增加按节点注入输入的入口。

- [ ] 两种比较分开报告：
  - 逐节点：每个节点喂归档的 QNN 输入码值，比较输出码值，得到各算子在各策略下的
    不一致数；
  - 级联：从归档输入连续执行，按拓扑序给出前一通过边界、首个失败边界、两侧编码和
    首个不同码值。
- [ ] 缺任一边界时结果为 `EVIDENCE_MISSING`，不退化为与独立参考比较。
- [ ] 对不一致的算子，只增加具名的新策略（例如定点输出重标定、非 FP64 的 Softmax
  或 Sigmoid），每个策略附测试和逐节点结果；不覆盖已有策略。
- [ ] 某算子没有任何策略能复现时记 `UNRESOLVED`，写明最小反例。
- [ ] 提交 `feat: locate the first QNN divergence`。

## Task 7：状态更新与报告

- [ ] 契约 `missing_evidence` 中已取得的项移除，`rounding.activation` 仅在全部节点
  逐码值复现时改为已裁定。
- [ ] `block_status` 仍为 `NOT_READY`：固定路线数值门和设备实现属于阶段 3。
- [ ] `docs/fixed/qnn-target-collection.md` 与 `contracts/fixed/qnn_aligned_numeric.md` 同步。
- [ ] `bash tests/run_all.sh` 通过；`ee5770b` 归档复验仍为 PASS。
- [ ] 报告中的数字从归档重新计算并逐项核对。
- [ ] 提交 `docs: record QNN evidence adjudication`。

## 执行记录

2026-12-08：Task 1–4 完成。Task 5 的门槛未通过（12 个位置中 6 个逐字节一致），按计划
停止；Task 6 未开始。详见 `docs/fixed/evidence/qnn-evidence-adjudication.md`。

2026-12-08 同意将门槛改为“只有逐字节一致的位置算证据，其余记缺失”。此后 Task 5、6、7
完成：边界归档含 6 个位置；首处分歧为 `rms1`；激活舍入保持 `ROUNDING_UNRESOLVED`。

## 本阶段结束时可能仍阻塞的项

- HTP 内部算子语义无法由具名策略复现时，激活舍入保持 `ROUNDING_UNRESOLVED`。
- 固定路线的输出与 KV 数值门需要单独裁定，不由本阶段决定。
- T512 prefill 没有编码表和图。
