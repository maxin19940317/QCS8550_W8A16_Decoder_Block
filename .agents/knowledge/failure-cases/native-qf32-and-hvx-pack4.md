# 原生 `qf32` 数值陷阱与 HVX 4-Row 打包反模式（R16–R17）

- **类型**：`CORRECTNESS / PERF_PATTERN`（R16 Code Review + R17 闭环实证）
- **适用范围**：SM8550 / QCS8550 Hexagon v73 128B HVX 向量化算子与硬件原生 `qf32` 路径。

---

## 1. HVX `trunc` 转 `floor` 精确负整数多减 1（`R16-P1-01`）
- **错误写法**：`Q6_Vw_vsub_VwVw(Q6_Vw_equals_Vsf(cl), Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(v_zero, est), 1))`
- **根因**：`Q6_Vw_equals_Vsf` 向零截断，对精确负整数（如 `-1.0f`）结果已是 `-1`，但 `est < 0` 仍为真，导致多减 1（输出 `-2`）。
- **正确范式**：
  ```c
  const HVX_Vector tr = Q6_Vw_equals_Vsf(cl);
  const HVX_Vector ic = Q6_Vw_vsub_VwVw(tr,
      Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vw(tr), cl), 1));
  ```
  仅在 `(float)trunc(cl) > cl`（存在小数部分的负数）时减 1，精确负整数与 `-0.0f` 均不减 1；须在 `hexagon-sim --mv73` 覆盖 `-1/-2/-0.0/±0.0001/±32768`。

## 2. AV 原生分支 `int32` 行修正溢出（`R16-P1-06`）
- **陷阱**：`(int32_t)p_total[row] * (128 + ve.offset)` 在非归一化极值（如 `512 × 65535 × 128 = 4.29e9 > INT32_MAX`）下触发有符号 `int32` 溢出（Host UBSan 可直接复现）。
- **正确范式**：先验证 `ve.offset ∈ [-255, 0]`，在 `int64_t` 中检查 `p_total[row] <= INT32_MAX / 255`（证明 `|high<<8|`、`|corr|`、`|centered|` 均 `< INT32_MAX`）；仅安全行进窄路径，越界行无缝回退精确 `int64_t` 宽位路径。

## 3. BOS Outlier 引发的 `float32` 尾数相消（`ef01dca`）
- **陷阱**：当 `out.scale` 被 BOS 大幅值（如 RMS `54.99` vs 普通 token `~0.46`）主导时，`(vx - vlow) * inv_span + 0.5f` 会先将小幅值 `vx` 与巨大 `-vlow` 相加，在 24-bit `float32` 尾数下造成严重有效位丢失。
- **正确范式**：改写为 `vx * (1.0f / out.scale) + (-out.offset + 0.5f)`（同时省 1 条 `vsub`）；同时确保 T1 单步 Decode（`fixed_encode_host_input`）与 T512 原生编码显式隔离，避免 T512 近似泄漏进 T1（`R16-P1-02`）。

## 4. HVX 栈缓冲 `memcpy(32)` 与 4-Way False Sharing（`c8b3abb` / `ad1ee17`）
- **反模式 A**：热循环内将 128B HVX 向量写入栈缓冲 `uint8_t buf[128]` 再做多次 32B `memcpy` 写 VTCM/DDR，引发严重非向量写与管线重同步开销（QK Query Pack 单处 25 行曾占 `3.922 ms`）。
  - **解法**：按 4 行批处理，用 `Q6_Vb_vpacke/vpacko(v, v)` + `Q6_W_vshuff_VVR(..., 32 / 64)`（与 `store_rows4` 同构）直接发射 128B 对齐 HVX 向量写（`-3.432 ms` MAX，100% bit-exact）。
- **反模式 B**：`for (i = index; i < jobs; i += 4)` 使 4 个 worker 按单行交错写同一条 128B panel Cache Line（4 × 32B）。
  - **解法**：按 4-row 组分配，使每个 worker 独占整条 128B Cache Line 并配 128B HVX 写回（Softmax `-1.377 ms` MAX，100% bit-exact）。
