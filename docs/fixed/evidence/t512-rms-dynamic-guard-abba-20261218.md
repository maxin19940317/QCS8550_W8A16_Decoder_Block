# Fixed T512 RMSNorm 逐 Lane 解析误差上界与深饱和放行 ABBA（R5-P2-04 + R5-P1-02）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
原 `RMS_HVX` 对全部 lane 使用固定 `0.125` 常数小数裕量且无条件拒绝所有饱和 lane，
导致 `PREP` 仍占 70.8 ms。新增显式开关 `-DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD`
（依赖 `FIXED_T512 + RMS_HVX`）：
1. 基于逐项浮点误差传播模型（输入整数转 float 0 误差，3 次参数转换 + 3 次 qf32 运算
   + 3 次 `Vsf_equals_Vqf32` 转换 + 1 次小数减法，理论累积 `<= 9.5u`），取 >2× 安全系数
   `24u = 1.5 * 2^-20` 并叠加常数底噪 `2^-12`，逐 lane 动态计算解析上界：
   `E_lane = 24u * (|product| + |bias_term|) + 2^-12`（要求 `E_lane < 0.25f`）；
2. 仅当整个不确定区间 `[estimate - E_lane, estimate + E_lane]` 严格落在同一内部整数桶
   `(k, k + 1) ⊂ (0, 65535)` 或严格落在单侧深饱和区 `(-∞, 0)` / `(65535, +∞)` 时接受 HVX
   结果；否则回退原精确 FP64 Oracle（保留原 FP64 平方和与 `root` 顺序不变）。

**状态：性能候选，未晋级默认。** 控制组为上一轮 395.7 ms 栈，候选仅额外启用
`-DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD`。

## 实测与归档（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **模拟器反例验证**：Hexagon v73 HVX 模拟器运行 `test_rms_hvx_guard.c`（覆盖 R3 灾难
  抵消反例 100 vs 101、全 0/全 65535、负 gamma、双侧饱和、近整数边界）→ **PASS**（0 mismatch）。
- **无 profile 完整调用 ABBA（clean 复测，pooled 10 次，无 DCVS 跳档）**：
  - Control A：p50 = **395.745 ms**（min 390.278 / max 396.915）
  - Candidate B：p50 = **363.766 ms**（min 344.842 / max 367.607）
  - **净节省：-31.979 ms（-8.081%）**，全部 10 次 B 样本与 A 样本无重叠（间隙 22.7 ms）；
    相对 R2 历史基线（1645.9 ms）累计 **-1282.1 ms（-77.9%，提速 4.52×）**。
  - 注：首次 ABBA 采样中 B2 发生一次 DCVS 自动升频跳档（114.0 ms），已作废不用于统计，
    本报告全部采用同频点 clean ABBA 复测数据。
- **独立 profile**（host wall p50 = 349.207 ms，各列独立 p50 不可相加）：
  - `PREP`（RMS）：70.755 → **40.538 ms**（-30.2 ms，1.75×）
  - `PROJECT`：**101.673 ms**（HMX 58.915 ms + SoA 重定标 `ROPE_WORK` 43.155 ms）
  - `QK_WORK`：**54.464 ms**（含复合 LUT 读回 35.719 ms）
  - `SWIGLU`：**38.455 ms**；`MIDDLE`：**38.411 ms**（含 `INPUT_ENCODE` 19.443 ms）；
    `SOFTMAX_WORK`：**24.444 ms**；`BIAS_ROPE`：**19.318 ms**；`AV_WORK`：**13.800 ms**；`COMMIT`：**12.434 ms**
- **正确性、栈与隔离**：ABBA + profile 共 30 次调用（180 张输出）**逐字节一致**；
  candidate 栈 6,296 / 3,248 B（零增长）；`common.test_build_contract` 42/42 通过；
  dynamic 默认构建 114 函数规范化反汇编一致。
- **身份与归档**：control / candidate / profile `build-identity.txt` SHA-256 分别为
  `5645af5ab9471aef9364b3b87c163227921fbf436e19e2383e31dd20225e341e`、
  `bb8a3bde7131c7b4294147501da8b85213f8053607dd3629ece63ed4853329c`、
  `70898ca0a4b876e894303e6cdcbe7e29523f351e0d0821c4d8dd79e5897b32d0`；
  `profile.tsv` SHA-256：`eb19af31d2f58f5f69ccc6f20b3c38e86b9f930dc58c7857f139438f4274abf5`；
  归档 `source/t512-rms-dynamic-guard-abba-20261218.tar.gz`（SHA-256 `e8551817d401a3e6a34518cc15c29fbc005dc5e8aef251bbef1d836b1d56d0a6`），已登记 manifest。
