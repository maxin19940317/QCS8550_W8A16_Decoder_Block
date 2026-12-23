# 04 · 数值契约、误差预算与边界证明

> **核心思维**：精度不是“跑一遍常用输入看 SNR 挺高就行”，而是**契约清晰 + 数学边界可证 + 极端反例全部锁死在单测里**。

---

## 1. 双轨数值契约与构建隔离（Strict vs Native）
- **显式分轨**：`scripts/build.sh` 与 `build-identity.txt` 通过 `numeric_contract` 显式区分：
  - `strict_fp64_reference`（`-DDECODER_BLOCK_FIXED_T512_STRICT`）：完整 `fp64` Oracle 语义，作为逐码参考标尺；
  - `native_qf32_approx`（默认 `-DDECODER_BLOCK_FIXED_T512`）：硬件原生 HVX `qf32` 近似路径，须报告逐张量**码差分位数（p50/p95/p99/max）与去零点 Cosine/SNR**，绝不冒充 `288/288 EXACT`。
- **T1 / T512 编码严格隔离**：T1 单步 Decode（`fixed_encode_host_input`）必须固定走严格 `fp64` 编码，绝不让 T512 的 `INPUT_NATIVE_QF32` 静默泄漏进 T1（以 Short/Long Decode `18/18` 与 `next.k/v` `0/128` 逐字节一致验收）。
- **调试采样（`DUMP`）与算法正交**：启用 `-DDECODER_BLOCK_FIXED_T512_DUMP=N` 不得剥离默认优化宏，必须直接采样实际运行候选。

## 2. Guard 与快速路径的证明义务
- **有限操作数 ≠ 有限中间结果**：所有快速路径（尤其是 `float32/qf32`）必须显式证明中间值域不溢出、不下溢，回退路径覆盖完整原始运算（含归约、平方根、类型转换与所有中间量化节点）。
- **Softmax 饱和后求和契约**：`panel->sums` 必须累加**饱和裁剪后**的最终 U16 概率码，严禁使用饱和前累加和（否则破坏 AV 中心化修正一致性）。
- **RoPE 混合符号与中间范围钳位**：RoPE LUT 不得跨不同符号域混用；原生 `qf32` RoPE 必须对 `by_cos`/`by_sin` 中间量做范围钳位，防止极端权重下放大码差。

## 3. 四大高频数值边界反例（必须永久纳入回归单测）
1. **HVX `trunc → floor` 精确负整数多减 1**：
   - `Q6_Vw_equals_Vsf(cl)` 为向零截断，严禁用 `est < 0` 减 1（会把 `-1.0f` 错算成 `-2`）；
   - 正确写法：`Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vw(tr), cl)`，并在 `hexagon-sim --mv73` 覆盖 `-1/-2/-0.0/±0.0001/±32768`。
2. **BOS Outlier 引起的 `float32` 尾数相消**：
   - 当量化区间被 BOS 大幅值主导时，`(vx - vlow) * inv_span + 0.5f` 会吞掉普通 token 有效位；
   - 必须改写为 `vx * (1.0f / out.scale) + (-out.offset + 0.5f)`。
3. **AV 原生分支 `int32` 行修正溢出**：
   - `(int32_t)p_total[row] * (128 + ve.offset)` 在非归一化极值（`512 × 65535 × 128`）下触发有符号 `int32` 溢出；
   - 入口先验 `ve.offset ∈ [-255, 0]` 并在 `int64_t` 检查 `p_total[row] <= INT32_MAX / 255`，越界无缝回退精确 `int64_t` 路径。
4. **4-Row 索引回绕防线**：
   - 边界检查必须写 `row0 > FIXED_AV_PANEL_ROWS - 4` 而非 `row0 + 4 > FIXED_AV_PANEL_ROWS`，杜绝 `SIZE_MAX - 3` 无符号回绕。
