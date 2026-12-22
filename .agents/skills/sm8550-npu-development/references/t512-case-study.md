# 历史案例：W8A16 T512 fixed route

仅作为工作流示范，不能当作新版本实测数据或所有模型的规则。来源：用户提供的 SM8550 自研 fixed_* C/H 文件和独立 profile（2026-12）。

模型/图：512 query rows、hidden 896、14 Q heads、2 KV heads、head dim 64、FFN 4864；QUInt16 activation/QInt8 weight。QNN trace 显示 HMX 事件与 HVX/DMA 调度，私有 W8A16 lowering、packing、时间单位未完全验证。

独立调用 p50/min/max 1645.857/1621.920/1667.636 ms；19.2 MHz；rep1–5、L=0。各列独立 p50 如下（不可相加作为完整调用 p50）：

| 阶段 | p50 ms |
|---|---:|
| PREP RMS | 257.759 |
| PROJECT | 356.234 |
| BIAS_ROPE | 288.852 |
| MIDDLE | 192.888 |
| SWIGLU | 93.475 |
| QKV_BIAS_WORK（Projection HMX相关） | 63.988 |
| ROPE_WORK（Projection 重定标） | 293.505 |
| QK_WORK | 140.384 |
| AV_WORK | 107.422 |
| INPUT_CHECK / INPUT_ENCODE | 3.567 / 60.807 |
| RESIDUAL1_WORK / RESIDUAL2_WORK | 62.359 / 66.669 |

历史判断：优先排查 Projection Epilogue、RoPE、RMSNorm 的标量计算。HMX 相关路径占比小仅表示当前自研热点，不证明 HMX 已达到 QNN 性能。Projection 的两子字段独立 p50 比约 4.59；不要用其和代替 PROJECT p50。

定位提示（重新确认当前源码和实际编译宏）：fixed_prefill.c::project；fixed_prefill_kernels.c::project_calculate(_hvx), rope_output_code, add_code；fixed_kernels.c::fixed_rmsnorm；fixed_prefill_hmx.c::fixed_prefill_hmx_project_codes, av_backend。注意 PROJ_DIRECT、PROJ_HVX、PARALLEL_ROWS 的兼容约束及 Profile 字段复用。

案例目标：先查 ELF 与 fast/fallback 命中率；候选优化包括 SoA + vector epilogue、整数 Add 消除 ldexp/floor、RMS 每行 gain、AV ZP0。没有新设备测量，不承诺加速倍数。

> Historical R2-era case only. Latest project snapshot is root `project-state/baseline.json`; do not combine historic independent p50, clock policies or profile semantics. R2–R9 reviews and experiment ledger are under root `evidence/`.
