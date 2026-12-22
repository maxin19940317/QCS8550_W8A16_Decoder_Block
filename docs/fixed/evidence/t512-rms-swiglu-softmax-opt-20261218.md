# T512 Prefill `RMS` / `SWIGLU` / `SOFTMAX` 三项单因子优化实测证据报告

## 1. 目标场景、路线与实验口径

- **路线与场景**：`qnn_aligned_fixed_a16_v1`，T512 Prefill（含紧随其后的 `T=1` decode 校验）
- **起点基线**：`QK_PIPELINE` 候选栈（`284.668 ms`）
- **设备与时钟口径**：QCS8550（`kalama`），`--transport 1`，时钟未锁频（ADVISORY）；每项独立构建同快照 Control A / Candidate B（无 profile）按 A1 → B1 → B2 → A2 交替采样（每臂 10 次有效样本 `rep1..5`），另配独立 `--profile` 归因。
- **输入与参考**：`build/task-8f-next2-device-clean`（4 份输入匹配 `artifacts/manifest.sha256`），CPU 参考 `build/rms-reference-refresh-20261218`。

## 2. 四轮单因子隔离 ABBA 汇总（ADVISORY，未锁频）

| 轮次 | 唯一新增开关 | Control A p50 (ms) | Candidate B p50 (ms) | 端到端净收益 | 目标阶段变化（独立 profile p50） | 静态栈 (main / worker) | 逐字节校验 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1a** | `RMS_HVX_SUM` | `283.678` (A1 `283.095` / A2 `284.726`) | **`275.506`** (B1 `275.669` / B2 `275.434`) | **`-8.172 ms (-2.881%)`** | `PREP`: `40.457 → 32.426 ms` | `6,920 / 3,568 B` | 180/180 EXACT |
| **1b** | `RMS_OPT` | `274.920` (A1 `273.607` / A2 `275.016`) | **`271.701`** (B1 `270.515` / B2 `272.312`) | **`-3.218 ms (-1.171%)`** | `PREP`: `32.426 → 30.793 ms` | `6,920 / 3,248 B` | 180/180 EXACT |
| **2** | `SWIGLU_OPT` | `271.356` (A1 `271.565` / A2 `270.956`) | **`267.776`** (B1 `267.770` / B2 `267.781`) | **`-3.580 ms (-1.319%)`** | `SWIGLU`: `41.434 → 33.337 ms` | `6,920 / 3,248 B` | 180/180 EXACT |
| **3** | `SOFTMAX_OPT` | `265.272` (A1 `265.934` / A2 `264.041`) | **`262.957`** (B1 `263.069` / B2 `262.845`) | **`-2.314 ms (-0.872%)`** | `SOFTMAX_WORK`: `24.423 → 20.951 ms` | `6,920 / 3,240 B` | 180/180 EXACT |

- 全部 4 轮均保持原量化/舍入/饱和契约与标量 Oracle 不变，默认构建路径未修改。
- 构建契约：`python3 -m unittest common.test_build_contract` 42/42 PASS。

## 3. 核心改动摘要

1. **`RMS_OPT`**（`src/fixed/dsp/fixed_prefill.c`）：将内循环极罕见 FP64 fallback 抽离为 `static __attribute__((noinline)) rms_fallback_32()`，并将 64-lane 输出合并为 1 条 `Q6_Vuh_vpack_VwVw_sat(int1, int0)` 128B 整向量存储，同时消除 `fixed_prefill_rms_part` 的 HVX 寄存器 spill，使 worker 最深栈从 `3,568 B` 降回 `3,248 B`。
2. **`SWIGLU_OPT`**（`src/fixed/dsp/fixed_prefill_kernels.c`）：在 `fixed_prefill_swiglu_hvx()` 内将 12 个 Q32 常量向量提到循环外，4-way 展开并 32-bit 合并写入 `silu_lanes`，64-lane 寄存器内直接 `Q6_Vuh_vpack_VwVw_sat` 写回 `product`（消除 77,824 次 `noinline` `rope_mul_hvx_32` 调用与栈中转），冷 fallback 抽离为 `swiglu_fallback_32()`。
3. **`SOFTMAX_OPT`**（`src/fixed/dsp/fixed_prefill_softmax.h/.c`、`src/fixed/dsp/fixed_project.c`）：新增 `fixed_prefill_softmax_av_pack()`，用 `Q6_Vuh_vmin_VuhVuh(delta, entries - 1)` 消除条件分支且保持小表 cache 局部性（不扩表），并在 HVX 归一化输出时直接 `Q6_Vb_vpacke_VhVh` / `Q6_Vb_vpacko_VhVh` 拆高低字节写入 `av_panel` 并向量归约 `panel_sum`。

## 4. 最新 Profile 阶段分布（Step 3 `b_profile`，`L=0`，`rep1..5` 独立 p50）

`host_wall_ms`：p50 `257.891 ms`（min `256.438`，max `262.134`）：
- `PROJECT`：`69.211 ms`（`QKV_BIAS_WORK` `66.996 ms`，`ROPE_WORK` 尾等待 `2.069 ms`）
- `SWIGLU`：`34.369 ms`
- `PREP`（RMSNorm）：`30.587 ms`
- `QK_WORK`：`24.242 ms`
- `MIDDLE`：`22.540 ms`（`INPUT_ENCODE` `3.315 ms`）
- `SOFTMAX_WORK`：`20.951 ms`
- `BIAS_ROPE`：`19.246 ms`
- `AV_WORK`：`13.864 ms`（`AV_REQUANT_WORK` `7.956 ms`，`AV_PACK_WORK` `4.051 ms`）
- `COMMIT`：`12.498 ms`
- `RESIDUAL1_WORK` / `RESIDUAL2_WORK`：`7.589 ms` / `8.625 ms`

## 5. 归档与 SHA-256 登记（均已写入 `artifacts/manifest.sha256`）

- `artifacts/source/t512-rms-sum-v2-abba-20261218.tar.gz`：`3fc7aa671c3c31c09b42fab24bf0dc841f2c9bed246d93b50d132741c96747d1`
- `artifacts/source/t512-rms-opt-abba-20261218.tar.gz`：`6e470a8421d2b7ede631e83a3454230b01571768cd1c6f405d78dcc945f84203`
- `artifacts/source/t512-swiglu-opt-abba-20261218.tar.gz`：`53a8358ff65db474be02f3a8b034ef9ad4163c9795d98749a3b0400ff5b63553`
- `artifacts/source/t512-softmax-opt-abba-20261218.tar.gz`：`11a531d84929a9394c5cb8d5b4c78e981ef0d8d2edc9b55d3caae332fedd7131`

## 6. 结论状态与未验证项

- **当前状态**：`性能候选`（显式开关，未改默认路径）
- **未验证项**：锁频复测、真实 QNN 设备 Tensor Dump 逐码值对比（`UNVERIFIED`）、完整 `short`/`long` decode 正式验收与 `MEMORY_TRACE` 栈复核。
