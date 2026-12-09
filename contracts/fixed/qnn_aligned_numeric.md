# QNN 对齐固定编码数值契约

机器可读内容在 `qnn_aligned_numeric.json`，由 `tools/fixed/import_qnn_numeric_contract.py` 从
固定来源生成；设计依据见 `docs/fixed/specs/2026-12-08-qnn-aligned-numeric-foundation-design.md`。

## 编码

`real = scale × (code + offset)`。激活为逐张量 U16；attention 消费的 K/V 另转为 U8；
投影权重为逐输出行 S8。`graphs` 给出单步 decode 的节点表（stateful 58 个编码张量，
L0 50 个）。KV 以 `k_out`、`v_out` 编码的 U16 码值存储。

## 宿主参考

- `tools/fixed/qnn_candidates.py`：权重与常量候选及差异报告；
- `tools/fixed/qnn_fixed_ref.cpp`：逐边界执行节点表，输出、K/V 和长度整体提交；
- `tools/fixed/run_qnn_reference.py`：short、long 场景编排。

舍入策略必须显式指定：`fp64_combined_half_away`、`fp64_combined_half_even`、
`fp64_split_half_away`、`fp32_combined_half_away`。

## 具名假设

| 名称 | 含义 |
| --- | --- |
| `node_output_fp64` | 节点内部以 FP64 计算，只在节点输出处量化 |
| `masked_slots_not_evaluated` | 掩码槽位不参与 softmax |
| `rope_cos_sin_repeated_halves` | 图输入 cos、sin 由现有 RoPE 表的两个半区各重复一次构成 |
| `derived_candidate_constants` | gamma、bias 编码由 FP32 原值推导 |
| `documented_candidate_weights` | 权重码值按规格 §6 候选公式生成 |

## QNN 证据

归档 `qnn-evidence/qnn-0.3c-formal-d2.tar.gz`（哈希见清单和 JSON 的 `evidence`）含四张图、
18 个常量、真机 `hidden_out`/`k_out`/`v_out`/`cos`/`sin` 和 long 初始 KV。权重与常量状态
为 `QUALIFIED_BY_EVIDENCE`；`tools/fixed/run_qnn_reference.py --evidence` 直接使用归档内容。
裁定结果见 `docs/fixed/evidence/qnn-evidence-adjudication.md`。

归档 `qnn-evidence/qnn-0.3c-boundaries.tar.gz` 含 6 个位置的 x86 模拟器中间张量；
`tools/fixed/locate_qnn_divergence.py` 据此做逐节点与级联比较。

## 限制

- RmsNorm 输出已裁定为 FP64 计算后向下取整（不随舍入策略改变）；投影按 256 粒度累加（末级舍入为经验拟合，仍有少量差 1）；BiasAdd 与 Add 已裁定为 15 位共指数定点求和；两个注意力矩阵乘沿用投影形式，K/V U8 转换按整数移位规则；Softmax 指数按 15 位小数截断、概率向下取整（仍有少量差异）；`v_out` 直接由 v 的 BiasAdd 输入换算；其余激活舍入与节点内部算法未裁定；中间张量只来自模拟器；宿主参考运行的 `block_status` 恒为 `NOT_READY`（设备路线的验收状态见 `qnn_aligned_acceptance.json`）。
- 参考结果与 QNN 输出不逐码值一致；级联比较的第一处分歧在投影或 RoPE 的 `Sign` 节点。
- 不带 `--qnn-prefix` 时，long 前缀由本参考生成（第 0 行用 C4096 L0，其余用 C4096
  stateful）；QNN 的初始 KV 是 FP32 参考量化值，只有归档里的那一份。
- T512 prefill 没有编码表，状态 `ENCODING_UNRESOLVED`。
