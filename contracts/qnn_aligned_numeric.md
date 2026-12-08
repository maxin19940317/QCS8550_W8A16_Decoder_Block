# QNN 对齐固定编码数值契约

机器可读内容在 `qnn_aligned_numeric.json`，由 `tools/import_qnn_numeric_contract.py` 从
固定来源生成；设计依据见 `docs/superpowers/specs/2026-12-08-qnn-aligned-numeric-foundation-design.md`。

## 编码

`real = scale × (code + offset)`。激活为逐张量 U16；attention 消费的 K/V 另转为 U8；
投影权重为逐输出行 S8。`graphs` 给出单步 decode 的节点表（stateful 58 个编码张量，
L0 50 个）。KV 以 `k_out`、`v_out` 编码的 U16 码值存储。

## 宿主参考

- `tools/qnn_candidates.py`：权重与常量候选及差异报告；
- `tools/qnn_fixed_ref.cpp`：逐边界执行节点表，输出、K/V 和长度整体提交；
- `tools/run_qnn_reference.py`：short、long 场景编排。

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

## 限制

- 舍入、常量完整编码与码值、QNN 权重字节和边界张量均未取证；`block_status` 恒为
  `NOT_READY`。
- 参考结果不代表 QNN 输出，也不能用于定位与 QNN 的第一处分歧。
- long 场景的 3968 行前缀由本参考生成，不是 QNN 实采；第 0 行用 C4096 L0 图和编码，
  其余用 C4096 stateful。QNN 侧第 0 行的来源未取证，阶段 2 须逐项核对。
- T512 prefill 没有编码表，状态 `ENCODING_UNRESOLVED`。
