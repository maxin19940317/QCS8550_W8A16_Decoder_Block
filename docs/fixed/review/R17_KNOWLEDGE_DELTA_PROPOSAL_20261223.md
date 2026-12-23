# R17 Knowledge Delta Proposal（2026-12-23，待审核提案）

> **治理声明**：本文件为待维护者审核的 Knowledge Delta 提案，**未经批准不得自动修改 `.agents/` 正式 Skill Library**。

---

## 1. 拟追加实验台账（`experiment-ledger.jsonl`）

| 稳定 ID | 变更内容 | QCS8550 MAX 实测 | 决定 | 依据 |
| :--- | :--- | :--- | :---: | :--- |
| `R17-STRICT-STACK` | 显式 `-DDECODER_BLOCK_FIXED_T512_STRICT`（继承 4-row QK/Softmax + 并行 Add + Input/KV HVX，保留严格 `fp64` 契约） | `52.012 ms` T512 / `6.409 ms` T1（原 R15 `59.952 ms`） | **RETAIN** | 同快照 `c6b0677` 实测，Short/Long Decode `18/18` 与 `next.k/v` 0 diff |
| `R17-RMS-INTERLEAVE-OPT` | `fixed_prefill_rms_part` Pass 1 HVX `vror` 归约 + Pass 2 双路交错 `Vqf32` | `34.829 -> 34.803 ms`（`-0.026 ms / -0.07%`） | **REJECT** | `2×ABBA` 处于噪声内，双路交错仍保留 3 次循环内 HVX spill，已回退 |

## 2. 拟沉淀规则与防错模式（对接 R16 L1/L2）

1. **HVX `trunc` 转 `floor` 精确范式**：在 Hexagon v73 上使用 `Q6_Vw_equals_Vsf(cl)` 截零后，**严禁**用 `est < 0` 判断减 1（会对精确负整数多减 1）；必须使用 `Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vw(tr), cl)`，仅在存在小数部分的负数上减 1，并在 `hexagon-sim --mv73` 覆盖精确负整数、`-0.0f`、邻值与饱和端点。
2. **AV 窄路径 `int64` 安全界证明**：在进入 `int32` 向量累加与行修正前，须显式校验 `ve.offset ∈ [-255, 0]` 与 `p_total[row] <= INT32_MAX / 255`，越界行无缝回退精确 `int64` 路径，杜绝非归一化极端输入触发有符号整数溢出。
3. **T1 / T512 编码契约隔离**：T1 单步 Decode（`fixed_encode_host_input`）与 T512 Prefill 原生编码路径须显式分离，并以 Short/Long Decode 全量 `0 diff` 验证零泄漏。
4. **节点 DUMP 正交化**：调试采样开关（`T512_DUMP`）不得剥离默认优化宏；`build-identity.txt` 须显式记录 `numeric_contract`（`strict_fp64_reference` / `native_qf32_approx` / `dynamic_a16_v1`）。
