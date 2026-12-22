# Fixed T512 QK 行求和融合与 32-bit 双码写回 ABBA（R5-P2-05）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
在 `QK_WORKSPACE_OPT`（54.5 ms）基础上新增显式开关
`-DDECODER_BLOCK_FIXED_T512_QK_EPILOGUE_OPT`（依赖 `FIXED_T512 + QK_WORKSPACE_OPT`）：
1. 在 `qk_backend` 中融合 Q 行抽取 + HVX 拆低/高字节写 VTCM + HVX 行求和归约，消除 112 次 `qrows` 中间拷贝与 458,752 次标量加法；
2. 在 `qk_readback_lut` 中对全命中且 `count == 32` 的完整可见 tile 采用 16 次 32-bit 双码合并写入。

**状态：性能候选，未晋级默认。**

## 实测与归档（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **无 profile 完整调用 ABBA（pooled 10 次）**：
  - Control A：p50 = **347.683 ms**（min 336.345 / max 349.557）
  - Candidate B：p50 = **344.412 ms**（min 319.478 / max 347.984）
  - **净节省：-3.271 ms（-0.941%）**，四轮方向一致（A1 347.6 → B1 344.1 → B2 345.8 → A2 347.7）；
    相对 R2 历史基线（1645.9 ms）累计 **-1301.4 ms（-79.1%，提速 4.78×）**。
- **独立 profile**（host wall p50 = 344.565 ms，各列独立 p50 不可相加）：
  - `PROJECT`：**108.708 ms**（HMX 63.4 ms + SoA 重定标 45.3 ms）
  - `QK_WORK`：54.481 → **53.084 ms**（含复合 LUT 读回 36.7 ms）
  - `PREP`（RMS）：**40.585 ms**；`SWIGLU`：**40.288 ms**；`SOFTMAX_WORK`：**24.501 ms**；
    `MIDDLE`：**23.252 ms**（含 `INPUT_ENCODE` 3.3 ms、`RESIDUAL1/2` 8.2 / 8.5 ms）；
    `BIAS_ROPE`：**19.482 ms**；`AV_WORK`：**13.980 ms**；`COMMIT`：**12.496 ms**
- **正确性、栈与隔离**：30 次调用（180 张输出）**逐字节一致**；candidate 主链栈降至 **6,288 / 8,192 B**，worker **3,248 / 4,096 B**；`common.test_build_contract` 42/42 通过；dynamic 默认构建 114 函数规范化反汇编一致。
- **身份与归档**：control / candidate / profile `build-identity.txt` SHA-256 分别为
  `9a6580a7899b690dc765555e653cb71bf02969e07a00507db012890a28f8c4eb`、
  `66adba24637c8c764e8533294d760606f91eb1da4d54490f3f4c098a1d8e264e`、
  `9fa6d4d80da99646859ceb75cd5af8919ea05bb5d6a3bbedd8222e5a9064ad86`；
  归档 `source/t512-qk-epilogue-opt-abba-20261218.tar.gz`（SHA-256 `49257e730342bf060ca598918a9a9b50fcb74b2762cb20f3beb768e5ad948010`），已登记 manifest。
