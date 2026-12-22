# Fixed T512 Input Encode 逐 Lane 解析误差上界与深饱和放行 ABBA

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
在 `INPUT_ENCODE_HVX`（19.4 ms）基础上新增显式开关
`-DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD`（依赖 `FIXED_T512 + INPUT_ENCODE_HVX`）：
采用与 `RMS_DYNAMIC_GUARD` 同款的逐 lane 解析误差上界
`E_lane = 24u * ((|x| + |low|) * inv_span) + 2^-12`（要求 `E_lane < 0.25f`），放行严格
落在同一内部整数桶 `(k, k + 1) ⊂ (0, 65535)` 或单侧深饱和区 `(-∞, 0)` / `(65535, +∞)`
的 lane，不安全 lane 回退原精确 `double` 除法与 `floor` 表达式。

**状态：性能候选，未晋级默认。**

## 实测与归档（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **无 profile 完整调用 ABBA（pooled 10 次）**：
  - Control A：p50 = **359.828 ms**（min 337.369 / max 364.619）
  - Candidate B：p50 = **347.458 ms**（min 325.610 / max 351.908）
  - **净节省：-12.370 ms（-3.438%）**
- **独立 profile**：`INPUT_ENCODE` 从 19.443 ms 降至 **3.312 ms**（相对原始 60.4 ms 累计 18.2×）；`MIDDLE` 从 38.411 ms 降至 **23.092 ms**。
- **正确性与栈**：30 次调用（180 张输出）**逐字节一致**；栈预算 6,296 / 3,248 B。
- **身份与归档**：candidate `build-identity.txt` SHA-256 `24b75d902115b32295e7d9d69233a93d94984b92b6c924d581233ca715a0bb33`；归档 `source/t512-input-dynamic-guard-abba-20261218.tar.gz`（SHA-256 `3b6e2cf613cd871cf0aba9fad4f1c868f6fdccd75aeae7b0881575c40c2d8d4f`），已登记 manifest。
