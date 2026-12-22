# Fixed T512 Input Encode HVX Guarded Reciprocal ABBA（R4-P2-03）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
R4 反汇编证实 `fixed_input_encode_finite` 内层循环逐元素调用 `__hexagon_divdf3@plt`
与 `floor@plt`（`INPUT_ENCODE = 60.408 ms`）。新增显式开关
`-DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX`（依赖 `FIXED_T512 + INPUT_HVX`）：
保留原 `low` / `span` 定义与全量有限性检查，在 HVX 中以 qf32 计算
`(x - low) * inv_span + 0.5f`，配合严格小数与幅值门控
（`fractional ∈ (0.125, 0.875)`、`estimate ∈ (0.125, 65534.875)`、
`(|x| + |low|) * inv_span < 131072.0f`），仅不安全 lane 回退原精确 `double` 除法与 `floor`。

**状态：性能候选，未晋级默认。** 控制组为含 R4-P1-02 修复的 594 ms 基线，候选仅额外启用
`-DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX`。

## 实测与归档（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **无 profile 完整调用 ABBA（pooled 10 次）**：
  - Control A：p50 = **594.199 ms**（min 581.084 / max 598.704）
  - Candidate B：p50 = **551.639 ms**（min 544.655 / max 557.350）
  - **净节省：-42.560 ms（-7.163%）**
- **独立 profile**：`INPUT_ENCODE` 从 60.408 ms 降至 **19.300 ms**（3.13×）；`MIDDLE` 从 80.331 ms 降至 **37.263 ms**。
- **正确性与栈**：30 次调用（180 张输出）与独立 CPU 参考**逐字节一致**；栈预算 6,024 / 3,248 B。
- **身份与归档**：candidate `build-identity.txt` SHA-256 `d607db48055ad376c1f7b3f4fd258ab21fa462925bc40faf8d45fd6c94f95e93`；归档 `source/t512-input-encode-hvx-abba-20261218.tar.gz`（SHA-256 `2688777185459f9f88a89f56f36ba38633cf0137bd710543336726539eca99dc`），已登记 manifest。
