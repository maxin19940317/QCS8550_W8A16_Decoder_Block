# QNN 对齐阶段 1：数值参考实施计划

日期：2026-12-08

规格：`docs/fixed/specs/2026-12-08-qnn-aligned-numeric-foundation-design.md` §5–§8、§10 阶段 1。
前置：阶段 0 已合入 `main`（`2aa9ebb`）。

## 目标

给出固定编码路线 `qnn_aligned_fixed_a16_v1` 的宿主参考：逐边界编码、拆开的
MatMul 与 Bias Add、编码 KV 事务、权重与常量候选及其差异报告。本阶段不实现 DSP
kernel，不解除任何 `ROUNDING_UNRESOLVED`、`EVIDENCE_MISSING`、`ENCODING_UNRESOLVED`
状态，不声称与 QNN 一致。

## 编写计划时已核实的事实

均为 2026-12-08 在本机复算，实施时由对应任务的测试或报告固化。

1. `QCS8550_Qwen_E2E/models/model.safetensors` 的 SHA-256 与清单
   `source/model.safetensors` 一致。
2. 用 §6 的权重候选公式从该模型的 BF16 权重复算，与当前 `weights.bin` 相比：
   scale 差异 0；码值差异 3847 / 14909440，最大码差 1。逐投影为 q 208、k 33、v 23、
   o 237、gate 1278、up 1345、down 723。总数与冻结方向文档记录一致。
3. 按 `scale = (max(x,0) - min(x,0)) / qmax`、`offset = round(min(x,0) / scale)` 计算的
   两个 gamma 与三个 bias 的 scale，与 `position0-constants.tsv` 的 4 位有效数字一致；
   `rms1_gamma` 的 offset 为 -4，下限 -0.1073，与 `position0.md` 记录的裁剪相符。
4. 同一容量下 L0 与 stateful 图的 `k_out`、`v_out` 编码相同；stateful 图的
   `past_k`、`k_out`、`k_cat`（v 同理）编码相同。`hidden_in`、`hidden_out` 在两图间不同。
5. 图拓扑只定义在兄弟仓库 `tests/qnn_phase0/` 的 `export_stateful.py`、
   `rewrite_onnx.py`、`rope_rewrite.py` 中，这三个文件**不在现规格 §2 的允许清单内**。

## 设计决定

- 数值内核用 C++17（`tools/fixed/qnn_fixed_ref.cpp` 及 `tools/fixed/qnn_fixed/*.hpp`），编排用
  Python 标准库。纯 Python 无法在可接受时间内跑完 512 步；不引入 numpy 依赖。
- 参考不包含、不链接 `src/dynamic/dsp` 和 `tools/dynamic/decoder_block_ref.cpp` 的任何代码。
- 舍入策略必须由命令行显式给出，没有默认值：
  `fp64_combined_half_away`、`fp64_combined_half_even`、`fp64_split_half_away`、
  `fp32_combined_half_away`。`combined` 指 `round(real/scale - offset)`，`split` 指
  `round(real/scale) - offset`。输出文件记录所用策略。
- MatMul、RMSNorm、Softmax、Sigmoid 等节点内部以 FP64 计算，只在节点输出处量化。
  这是具名假设 `node_output_fp64`，不是 QNN 语义结论。
- 掩码槽位不参与参考的 softmax：掩码值 -100 对应的概率在 U16 `attention_probs`
  编码下为 0。

## 全局约束

- `tests/run_all.sh` 不依赖兄弟仓库、模型文件、设备或仓库外归档。
- 不覆盖 `weights.bin`、`constants.bin`；所有生成物写入 `build/`。
- 当前动态路线的源码、验收结论和 `ee5770b` 归档复验不变。
- C++ 以 `-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror` 编译；Python 兼容 3.8。
- 单测命令：`PYTHONPATH=tools:tests python3 -m unittest <模块>`（在 WSL 仓库根目录）。
- 每个任务单独提交。

---

## Task 1：冻结图拓扑与常量摘要

**文件：** 修改规格 §2、`tools/fixed/import_qnn_numeric_contract.py`、
`contracts/fixed/qnn_aligned_numeric.json`、`tests/fixed/test_import_qnn_numeric_contract.py`。

- [ ] 规格 §2 允许清单增加三个脚本，并固定 SHA-256：
  - `export_stateful.py` `09b77e6da9af2adbf7ca36c22e2c6325bf60f3b5100f2c947a212231352a8e88`
  - `rewrite_onnx.py` `589fb33311b07e425c956da1aefc7f3f7e18d03972c4f0813b01099b32235c0c`
  - `rope_rewrite.py` `91cacc6369e6b86490d121d92053e4d50960e9d64c72782ece0d82dbc1bab05e`
- [ ] 契约增加 `graphs.stateful` 与 `graphs.l0`：按拓扑顺序列出
  `{output, op, inputs}`。节点表手写在导入器中，对照上述脚本评审；导入器不执行这些
  脚本。
- [ ] 契约增加 `constant_summaries`：`position0-constants.tsv` 中 gamma、bias 的 scale
  原文字符串。
- [ ] 测试：每个场景编码表中的张量都恰好出现一次（图输入或某节点输出）；节点输入
  先于使用处产生；`scaled_qk_nfc`、`masked_qk_ncf` 为同编码重排；缺失或多余张量时
  导入失败。
- [ ] 按阶段 0 的命令重新生成两次并逐字节比较。
- [ ] 提交 `feat: freeze QNN graph topology in the numeric contract`。

## Task 2：编解码原语

**文件：** 新增 `tools/fixed/qnn_fixed/codec.hpp`、`tests/fixed/unit/test_qnn_codec.cpp`、
`tests/fixed/unit/test_qnn_codec.sh`；修改 `tests/run_all.sh`。

**接口：**

```cpp
enum class Policy { Fp64CombinedHalfAway, Fp64CombinedHalfEven, Fp64SplitHalfAway, Fp32CombinedHalfAway };
struct Encoding { double scale; int32_t offset; int32_t qmin; int32_t qmax; };
struct Counts { uint64_t low, high, inside; };
void validate(const Encoding&);                       // 非法时抛异常
void quantize(const double* real, size_t n, const Encoding&, Policy, int32_t* codes, Counts&);
void dequantize(const int32_t* codes, size_t n, const Encoding&, double* real);
```

- [ ] 先写测试：U16 的 offset 超出 `[-65535,0]`、U8 超出 `[-255,0]`、scale 非正或
  非有限均抛异常；NaN、Inf 输入抛异常且 `codes` 与计数保持调用前内容。
- [ ] 先写测试：负半值处四个策略的期望码值逐一写死；两端饱和计数；S8、S32 范围。
- [ ] 实现：先整体校验输入，再写输出。
- [ ] 提交 `feat: add fixed encoding primitives for the QNN reference`。

## Task 3：权重与常量候选及差异审计

**文件：** 新增 `tools/fixed/qnn_candidates.py`、`tests/fixed/unit/test_qnn_candidates.py`。

**接口：** `python3 tools/fixed/qnn_candidates.py MODEL WEIGHTS_BIN build/<新目录>`。

- [ ] `MODEL` 的哈希必须等于清单 `source/model.safetensors`，`WEIGHTS_BIN` 等于
  清单 `weights.bin`，否则失败且不建目录。
- [ ] 权重按规格 §6：`scale = FP32(amax/127)`；`amax == 0` 或 FP32 scale 为 0 的行
  全零；否则 float64 比值、半值远离零、限幅 `[-127,127]`。输出
  `weights_candidate.bin`（现有字节布局）。
- [ ] 常量候选：gamma（U8）与 bias（U16）用上文事实 3 的公式，标
  `DERIVED_CANDIDATE`；与 `constant_summaries` 的 4 位有效数字不符则失败。
  `rms*_bias_reshape`、`rope_sign`、`attention_scale`、`o_in_zero` 用精确值 0、±1、
  0.125、0，标 `EXACT_VALUE_ENCODING_UNKNOWN`。
- [ ] 输出 `weight_diff.tsv`（投影、scale 差异数、码值差异数、最大码差、总数）和
  `constants.json`。
- [ ] 单测用微型合成 safetensors，覆盖全零行、scale 下溢行、半值、哈希不符。
- [ ] 用真实模型运行一次，结果必须等于事实 2；把该表写入
  `docs/fixed/evidence/qnn-weight-candidate-audit.md`，状态仍记 `DOCUMENTED_CANDIDATE`。
- [ ] 提交 `feat: audit QNN weight and constant candidates`。

## Task 4：MatMul 与 Bias Add

**文件：** 新增 `tools/fixed/qnn_fixed/linear.hpp`、`tests/fixed/unit/test_qnn_linear.cpp`（并入
`test_qnn_codec.sh`）。

**语义：** `acc[n] = Σ_k w[n][k] * (x[k] + x_offset)`，INT64；
`real = acc * w_scale[n] * x_scale`（FP64，按此次序）；量化到 MatMul 输出编码。
Bias Add 单独执行：两路反量化后相加，再量化到 `q`、`k`、`v` 编码。

- [ ] 先写小矩阵测试，期望值手算写死：非零 offset、正负权重、零 scale 行、两端饱和。
- [ ] 先写测试：构造一组输入，使“合并 bias 只量化一次”与“两次量化”结果不同，
  断言实现取后者。
- [ ] 实现并提交 `feat: add split MatMul and BiasAdd reference`。

## Task 5：逐边界 Block 参考与编码 KV 事务

**文件：** 新增 `tools/fixed/qnn_fixed/block.hpp`、`tools/fixed/qnn_fixed_ref.cpp`、
`tests/fixed/unit/test_qnn_block.py`。

**接口：** 尺寸（hidden、heads、kv_heads、head_dim、ffn）从输入描述文件读取，便于用
微型尺寸测试。

```text
qnn_fixed_ref --graph l0|stateful --policy NAME --spec build/.../spec.txt
              --hidden H.f32 --first L --steps N --kv-in DIR --out DIR
              [--dump TENSOR ...] [--fail-at TENSOR]
```

- [ ] 按 `graphs` 节点表逐节点执行；每个编码张量记录 `min_code`、`max_code`、
  `low`、`high`、`count` 到 `trace.tsv`；`--dump` 写出该张量的完整码值。
- [ ] K/V 以 U16 码值存储（`k_out`、`v_out` 编码）。attention 消费前经
  `k_cat`、`v_cat` 再转为 `converted_kv` 的 U8 编码。
- [ ] 一次调用内先写暂存区；输出、新增 K/V 和长度全部成功后一起提交。
- [ ] 先写测试（微型尺寸）：与测试内独立的纯 Python 实现逐张量比较码值；
  L0 与 stateful 两种图各一例；U8 转换确实影响结果。
- [ ] 先写故障注入测试：对 `q_matmul_split`、`k_out`、`attention_probs`、
  `hidden_out` 分别 `--fail-at`，以及非有限输入；断言退出非零、无输出文件、
  `--kv-in` 目录内容与长度逐字节不变。
- [ ] 提交 `feat: add encoded QNN block reference with transactional KV`。

## Task 6：场景运行器

**文件：** 新增 `tools/fixed/run_qnn_reference.py`、`tests/fixed/unit/test_run_qnn_reference.py`；
修改 `contracts/fixed/qnn_aligned_numeric.md`（新增，中文说明与限制）、`README.md`。

**接口：** `python3 tools/fixed/run_qnn_reference.py INPUTS CANDIDATES build/<新目录> --policy NAME --scene short|long|prefill`

- [ ] short：位置 0 用 `short_l0`，1..511 用 `short_stateful`。
- [ ] long：0..3967 的前缀只执行到 `k_out`、`v_out`（它们不依赖历史），用
  `long_stateful` 编码；3968..4095 用完整 `long_stateful`。测试断言前缀捷径与完整
  执行在微型尺寸上逐字节一致。
- [ ] prefill：直接返回 `ENCODING_UNRESOLVED`，退出码 3，不生成输出。
- [ ] 输入按清单核对哈希；`identity.tsv` 记录策略、假设名、契约哈希、候选哈希和
  参考源码哈希。
- [ ] `summary.tsv` 记录逐边界饱和总数、首个出现饱和的位置，以及
  `block_status=NOT_READY`。
- [ ] 提交 `feat: run QNN fixed reference scenes`。

## Task 7：验证与报告

- [ ] `bash tests/run_all.sh` 全部通过。
- [ ] 复验 `ee5770b-formal.tar.gz` 仍为 `device evidence: PASS`。
- [ ] 用真实输入跑 short、long，四个舍入策略各一次。
- [ ] 报告写入 `docs/fixed/evidence/qnn-fixed-reference-report.md`：各策略下逐边界饱和数、
  策略之间 `hidden_out` 的差异、对现有 FP32 KV 参考输出的逐位置相对 L2。后两项只
  报告，不设门，不据此选定舍入策略。
- [ ] 报告中的每个数字与 `build/` 下生成表逐项复算一致。
- [ ] 提交 `docs: record QNN fixed reference results`。

## 批准记录与跟踪项

2026-12-08 批准扩展来源清单，批准 C++17 数值内核与 Python 标准库编排。附加要求：
long 场景的 3968 行前缀由本阶段参考实现生成，Task 6/7 记录其编码和哈希，供阶段 2
与实采前缀逐项核对。

2026-12-08 追加裁定：long 前缀第 0 行改用 C4096 L0 图和编码。Task 6 中“0..3967 全部用
`long_stateful`”被此项取代，原做法保留为诊断开关 `--prefix-row0 stateful`。

跟踪项（原定阶段 2 接收正式归档前修复，2026-12-08 已修复：图文件必须是字符串且列在
`files.sha256` 中）：`tools/fixed/qnn_evidence.py` 的图文件
校验用 `listed.get(graph_file) == graph_sha256`，当 `graph_file` 不存在且 `graph_sha256`
为 `null` 时两侧都是 `None`，会通过校验。

## 本阶段结束时仍然阻塞的项

- 舍入策略、常量码值、QNN 权重字节与边界张量：需阶段 2 的 `qnn-evidence/` 归档。
- “与 QNN 的第一处分歧”：同上。
- T512 prefill：没有编码表。
