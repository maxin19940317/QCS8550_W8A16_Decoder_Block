# 历史起点案例：W8A16 T512 Fixed Route（R2 基线 → R15 演进指引）

本文件记录 R2 起点剖析的工作流示范，不能当作当前版本实测数据或所有模型的通用规则。来源：SM8550 自研 `fixed_*` C/H 早期实现与独立 profile（2026-12）。

## 起点配置与 R2 剖面（2026-12，仅历史示范）

模型/图：512 query rows、hidden 896、14 Q heads、2 KV heads、head dim 64、FFN 4864；QUInt16 activation / QInt8 weight。QNN trace 显示 HMX 事件与 HVX/DMA 调度，私有 W8A16 lowering、packing 与时间单位未完全验证。

R2 独立调用 `p50 / min / max = 1645.857 / 1621.920 / 1667.636 ms`（19.2 MHz，`rep 1–5`，`L = 0`）。各列独立 p50 如下（**不可相加作为完整调用 p50**）：

| 阶段 | R2 起点 p50 (ms) |
|---|---:|
| PREP RMS | 257.759 |
| PROJECT | 356.234 |
| BIAS_ROPE | 288.852 |
| MIDDLE | 192.888 |
| SWIGLU | 93.475 |
| QKV_BIAS_WORK（Projection HMX 相关） | 63.988 |
| ROPE_WORK（Projection 重定标） | 293.505 |
| QK_WORK | 140.384 |
| AV_WORK | 107.422 |
| INPUT_CHECK / INPUT_ENCODE | 3.567 / 60.807 |
| RESIDUAL1_WORK / RESIDUAL2_WORK | 62.359 / 66.669 |

## 历史诊断逻辑

优先排查 Projection Epilogue、RoPE、RMSNorm 的标量计算。HMX 相关路径占比小仅表示当前自研热点，不证明 HMX 已达到 QNN 性能。Projection 的两子字段独立 p50 比约 4.59；不要用其和代替 `PROJECT` p50。

定位提示（使用前须核对当前源码与实际编译宏）：`fixed_prefill.c::project`、`fixed_prefill_kernels.c::project_calculate(_hvx) / rope_output_code / add_code`、`fixed_kernels.c::fixed_rmsnorm`、`fixed_prefill_hmx.c::fixed_prefill_hmx_project_codes / av_backend`。

## R2 → R15 实证演进指引

经 R2–R15 连续单因子 `2×ABBA` 实证（逐次引入 Blocks32、SoA Q40 重量化、4-worker 流水线、`DMA_SYNC`、`ACTPAR`、`SWIGLU_VTCM_LUT`、`QK_VTCM_LUT`、`COMMIT_OPT`），QCS8550 MAX T512 P50 已由 R2 起点 **`1645.857 ms`** 收敛至 R15 主保留候选 **`60.340 ms`**（TURBO `67.310 ms`，`288/288 EXACT`），并已完成 3 宏构建收敛（`-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_DSP_CORNER=...`）。

> 本文件仅保留 R2 起点剖面作为方法论示范；最新项目基线、完整复现配置栈与历轮实验台账见 `.agents/project-state/baseline.json`、`.agents/knowledge/kernel-recipes/reproducible-t512-stack.md` 与 `.agents/evidence/`，严禁将历史不同阶段的独立 p50、时钟策略或 profile 字段混用相加。
