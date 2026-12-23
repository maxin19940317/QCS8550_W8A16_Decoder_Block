# R16 Knowledge Delta Proposal（2026-12-23，待审核提案）

> **治理声明**：本文件为待维护者审核的 Knowledge Delta 提案，**未经批准不得自动修改 `.agents/` 正式 Skill Library**。

---

## Delta-1：Plan B（硬件原生 HVX `qf32` 无 Guard 路径）的架构适用边界

- **来源证据**：`6a71394`, `5e78ea6`, `624d167`, `2b8f278`, `ef01dca`（QCS8550 单快照 `2×ABBA`）。
- **已证实规律（`OBSERVED`）**：
  1. **Standalone HVX-bound 阶段收益巨大（`RETAIN`）**：移除 `fp64` bit-exact Guard/Fallback 后，7 项优化累计砍掉 `19.32 ms` MAX（`-32.02%`）并降低调用栈约 35%：
     - `RMS_NATIVE_QF32`（`-6.00 ms`）、`ADD_PARALLEL`（`-2.98 ms`）、`ROPE_NATIVE_QF32`（`-2.34 ms`）、`SWIGLU_NATIVE_INT`（`-2.23 ms`）、`SOFTMAX_NATIVE_QF32`（`-2.15 ms`）、`AV_NATIVE_QF32`（`-1.42 ms`）、`INPUT_NATIVE_QF32`（`-1.02 ms`）。
  2. **HMX-pipelined 阶段零/负收益（`REJECT`）**：
     - `PROJ_NATIVE_QF32`（`+0.915 ms`）与 `QK_NATIVE_CLAMP`（`+0.292 ms`）均位于已被 HMX Producer 掩盖的消费者侧，去掉整数/LUT 查表不仅无壁钟收益，反增尾延迟与精度风险，已彻底回退并应记入 `experiment-ledger.jsonl` 为 `REJECT`。
- **建议合入位置**：`.agents/evidence/experiment-ledger.jsonl`、`.agents/knowledge/kernel-recipes/reproducible-t512-stack.md`。

---

## Delta-2：BOS Outlier 场景下的 `float32` 尾数相消陷阱

- **来源证据**：`ef01dca`（Qwen2.5 Layer 0 Token 0 BOS RMS `54.99` vs 普通 token `~0.46`）。
- **根因（`OBSERVED`）**：当 `out.scale` 被 BOS 大幅值主导时，量化编码写成 `(vx - vlow) * inv_span + 0.5f` 会把小幅值 `vx` 先加上巨大 `-vlow` 再乘以极小 `inv_span`，在 `float32` 24-bit 尾数下造成严重有效位丢失（导致 `prefill.v.u16` 出现 `116 ULP` 误差）。
- **正确范式**：改写为 `vx * (1.0f / out.scale) + (-out.offset + 0.5f)`，先放大再加偏置，同时省去 1 条 `vsub`，将 `prefill.v.u16` `max_err` 从 `116 -> 63 ULP`、`SNR` 从 `75.02 -> 86.29 dB`（结合 RoPE 中间量 `by_cos/by_sin` 范围钳位，`prefill.k.u16` 从 `104 -> 25 ULP`、`SNR` `81.92 -> 91.67 dB`）。
- **建议合入位置**：`.agents/knowledge/failure-cases/`（新增 `bos-outlier-fp32-cancellation.md`）。

---

## Delta-3：Hexagon HVX 两大内存反模式（栈缓冲 `memcpy(32)` 与 4-Way False Sharing）

- **来源证据**：`c8b3abb`（`-3.432 ms`）、`ad1ee17`（`-1.377 ms`），均 36/36 Tensor `0 diff`。
- **反模式 A（HVX-to-Scalar 栈重同步停顿）**：
  - 在热循环内将 128B HVX 向量先存到栈上 `uint8_t buf[128]`，再执行 4 次 32B `memcpy` 写入 VTCM/DDR，会触发严重的 HVX-to-Scalar 管线重同步 stall 与非 128B 向量写开销。在 `QK_WORK`（`6.11 ms`）中仅此一处 25 行循环就占了 **`3.922 ms`（64.1%）**。
  - **解法**：按 4 行批处理，使用 `Q6_Vb_vpacke/vpacko` + `Q6_W_vshuff_VVR(..., 32 / 64)`（与 `store_rows4` 同构）直接发射 128B 对齐 HVX 向量写，零栈缓冲、零 `memcpy`、100% bit-exact。
- **反模式 B（4-worker 按单行交错写同一 128B Cache Line）**：
  - `for (i = index; i < jobs; i += 4)` 使 4 个 worker 并发写同一条 128B panel Cache Line（每行 32B × 4 = 128B），触发 4-way False Sharing。
  - **解法**：改为按 4-row 组分配（每个 worker 独占整条 128B Cache Line）并配合 4-row 128B HVX 写，再砍 `-1.377 ms`。
- **建议合入位置**：`.agents/knowledge/failure-cases/`、`.agents/skills/npu-kernel-engineer/SKILL.md`（按需引用）。

---

## Delta-4：新默认基线刷新提案

- 建议在 `.agents/project-state/baseline.json` 保留 R9–R15 历史基线的同时，登记最新默认基线：
  - `ef01dca`（Plan B 晋级基线）：MAX `40.741 ms` / TURBO `46.198 ms`
  - `034f5fb`（R16 4-row HVX + Input/KV 基线）：MAX **`34.852 ms`** / TURBO **`38.362 ms`**（T1 Next `6.424 ms` / `6.844 ms`）
