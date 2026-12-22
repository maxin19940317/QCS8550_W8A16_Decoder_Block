# R6 RMS_HVX_SUM Exact Root 与 Dynamic Guard 误差证明

- 日期：2026-12-18
- Route：`qnn_aligned_fixed_a16_v1`，V73，T512
- 基础源码：`7c218fbcf0faf7e0ebf7f3e962a404355407c3ee` 加 R6 未提交候选及本次 P1 修复
- 状态：**DERIVED + REPRO-HOST + V73 SIM 通过；真机正式验收 BLOCKED；不晋级生产默认路径**
- 硬件依据：SDK 6.6.0.0 内 `80-N2040-54 Rev.AB`，§5.6 Qfloat、§6.8/6.14 指令定义。qf32 不是 IEEE single：没有 Inf/NaN，采用 Qfloat 舍入并饱和；PRM 指出多数算法比 IEEE 少一位精度。

## 1. 原契约与 Exact Root 修复

独立 Scalar Oracle 保持 `src/fixed/dsp/fixed_kernels.c` 中的顺序：

```c
sum = 0;
for (i = 0; i < 896; ++i) {
    value = ((double)x[i] + in.offset) * in.scale;
    sum += value * value;
}
root = sqrt(sum / 896 + epsilon);
value = input / root * gamma[i] + bias[i];
code = floor(value / out.scale - out.offset);
```

`RMS_HVX_SUM` 仅在快路径使用整数平方和。任何 lane 需要 fallback 时，当前行只重算一次上述 sequential Binary64 root，并把所有 fallback lane 都切换到该 root；新整数 root 不再传入 fallback。新 root 非有限或不为正、`row_scale` 非正规、参数超出证明域时，整行调用原 `fixed_rmsnorm`。Mutation `FIXED_PREFILL_MUTATION_RMS_NEW_ROOT_FALLBACK` 强制恢复新 root fallback，测试必须失败。

R6 反例在 V73 上修复前为 `actual=58631, expected=58632`，修复后一致；Mutation 再次产生同一差异。

## 2. 整数归约位宽

输入码和 offset 域使 `|x[i]+offset| <= 65535`，因此：

- `sum_sq <= 896 * 65535^2 = 3,848,173,257,600 < 2^42`，可由 Binary64 精确表示；
- 每个 32-bit limb 最多累加 28 项，`28 * 65535 = 1,834,980 < 2^21`；
- `total_lo + (total_hi << 16)` 在 `uint64_t` 中无损失。

整数平方和在实数域等于原平方和，但不等于原 Binary64 舍入序列。

## 3. 原 root 与新 root 的差异界

以下证明只适用于本次显式限制的正常归约域：`in.scale ∈ [2^-500, 2^490]`，输入 offset 在 `[-65535,0]`，所有快速路径浮点参数均为零或正常 FP32，row scale 为正常 FP32。域外使用原 Oracle，不声称快路径等价。

令 `u=2^-53`，`S` 为实数平方和。每个输入乘法和平方至多各引入一次相对舍入；顺序求和的 896 项均为非负，无抵消。采用标准 `γ_k=ku/(1-ku)` 模型，可将原顺序和与 `S` 的相对差保守界为 `γ_898`。新路径的 `scale_sq`、整数到 Binary64 转换和乘法至多引入 `γ_2`。两条路径再各自执行除以 896、加 epsilon 和 sqrt，统一放大后得到保守界：

```text
|A_old - A_new| <= γ_901 * A，A = S/896 + epsilon > 0
|root_new - root_old| <= 2^-42 * root_old
```

这里使用更宽松的 `2^-42`，覆盖 sqrt 舍入和两个根之间的比值；它远小于 qf32 模型单位 `q=2^-23`。整数归约、scale_sq 舍入、除法、epsilon、sqrt 均被纳入，而不是只证明整数不溢出。

## 4. Dynamic Guard 放行条件

采用保守 qf32 误差模型：每次 qf32 算术或 IEEE/qf32 转换用 `q=2^-23` 及操作数绝对值之和界定误差；Binary64 残差和零点转换由绝对底噪覆盖。记：

```text
M = |product| + |bias_f|
E_int = 24 * 2^-24 * M_hat + 2^-12 = 12q * M_hat + 2^-12
E_hi  = E_int + 2^-6
```

展开 root/row_scale/gamma/bias 转换、两次乘法、一次加法、各次 qf32/IEEE 转换和小数/阈值谓词，得到：

```text
|original_code_real - estimate| + predicate_uncertainty_interior <= 10q * M + 2^-12
```

根差 `2^-42` 已包含在上述系数内。`M_hat` 与 `M` 的相对差由同一 qf32 加法模型界定，因此 `12q * M_hat` 对 `10q * M` 保持外向保守。分域底噪说明：
- 对 `[0, 1]` 内部小数比较（`fractional` 与 `E_int`、`1 - E_int`）及 `0` 下边界比较（`estimate` 与 `±E_int`），操作数量级 `<= 1`，qf32 比较舍入上界 `2q = 2^-22`，`2^-12` 底噪保留 >256× 保守裕量；
- 对 `65535` 上边界比较（`limit ± E_hi`），操作数量级 `65535 ≈ 2^16`，qf32 比较舍入间隔 `65536q = 2^-7`，因此叠加 `2^-6`（留 2× 裕量）得到 `E_hi = E_int + 2^-6`。

于是 `E_int`/`E_hi` 在各自比较域内均严格覆盖总不确定量。当 `E_int < 0.25` 且整个估计区间严格位于同一内部整数桶或同一深饱和侧时，原 Scalar Oracle 与 HVX 写入码相同。其余 lane 全部使用 Exact Root fallback。非有限参数、非零次正规参数、root/row_scale 异常和证明域外输入不接受快路径。

`INPUT_DYNAMIC_GUARD` 使用同一保守分域框架：`M=(|x|+|low|)*inv_span`，快路径只接受正常 `low/inv_span` 和正常或零输入；非零次正规输入回退原 double 表达式。内部/下界底噪为 `2^-12`，`65535` 上界叠加 `2^-6`。

证据等级：以上为标准浮点误差模型下的 **DERIVED**；V73 PRM 未给出所有非法/极端输入上的快速路径保证，因此域外一律回退。样本测试不是证明的替代品。

## 5. 实际执行结果

命令：

```bash
bash tests/fixed/unit/test_fixed_rms_hvx_sum.sh
bash tests/fixed/unit/test_fixed_input_dynamic_guard.sh
```

结果：

- RMS Host：`PASS rows=134 codes=120064`；V73 SIM 同数零误码，含 R6 gamma 边界、灾难抵消、双侧饱和、极小 scale 和 128 行近整数随机用例。
- RMS new-root Mutation：V73 SIM 按预期失败 `actual=58631, expected=58632`，脚本返回 PASS（Mutation 被捕获）。
- Input Host + V73 SIM：`PASS codes=98304 low=22271 high=22552`，含近整数、随机、双侧饱和、非零次正规及非有限输入。

## 6. 未验证事项与性能边界

- **BLOCKED**：manifest 绑定的 `hidden_short.f32` 当前缺失，未执行真实模型 dump 的 false-accept 检查、完整 prefill/next、short/long decode 或 QNN dump 验收。
- **NOT RUN**：真机并发/故障注入、生产 ELF 的最终 stack/high-water、修正后 No-profile ABBA。当前不能沿用 262.957266 ms 作为修复后性能。
- **UNVERIFIED**：生产输入上的 lane fallback 比率、Exact Root 重算行数及其性能成本；后续诊断构建必须分别统计，不能用 Host 数学模拟代替。
- 本证明和测试不推出 QNN bit-exact、模型质量、生产默认资格或完整模型吞吐。
