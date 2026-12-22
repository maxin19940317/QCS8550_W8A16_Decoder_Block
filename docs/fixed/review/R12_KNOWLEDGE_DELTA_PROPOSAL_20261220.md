# R12 Knowledge Delta Proposal（2026-12-20 修订版）

- **Proposal ID**：`KD-R12-20261220`
- **Maintainer decision**：`PROPOSED`（待维护者审核批准；**本轮未自动修改 `.agents/` Skill Library 或正式规范/门禁**）
- **Scope**：SM8550 / QCS8550（Hexagon v73）`qnn_aligned_fixed_a16_v1` 路线
- **Evidence Basis**：R12 实证交付 `docs/fixed/review/R12_EXECUTION_HANDOFF_20261220.md` 与归档产物 `build/r12-phase1-20261220/`、`build/r12-phase2-20261220/`

---

## Delta 1：DMA `FAILED_UNDRAINED` 所有权保持与 `fixed_block_busy` 逆序释放契约

- **拟更新目标**：`npu-runtime-engineer` / `vtcm-memory-planner` 故障清理规范
- **证据类型**：`REPLAY` + `RAW`（Host 真实源码抽取回放与变异 `test_r11_p1_01_02.py` + `test_fixed_lifecycle.sh` 4 变体 ASan/UBSan + `test_fixed_tsan.sh`）
- **独立定级**：宿主与仿真层 `PASS`；**物理芯片 DM0 硬件挂起故障注入为 `UNVERIFIED`**；与性能优化项完全解耦。
- **核心发现**：
  1. 当 DMA 进入 `FAILED_UNDRAINED` 时，仅跳过子缓冲 `free()` 与 `HAP_compute_res_release()` 远远不够：若析构函数返回 `void` 且仍释放顶层结构体 `free(h)` 或允许上层 `session_teardown` 返回成功，将造成唯一资源所有权永久丢失且在 DMA 未静默时撤销 power vote。
  2. 正确模式为：将底层析构改为返回 `int`，不仅对 DMA 未静默返回 `-1`，**对 `HAP_compute_res_hmx_unlock`、`HAP_compute_res_release` 与 HMX `power(h, 0)`（`HAP_power_set` 断电）的失败同样必须保留对应状态位、返回 `-1` 且绝不释放 `h`**（因为 `h` 本身即 `HAP_power_set` 的 context 指针，失败后释放 `h` 将永久丢失断电重试句柄）；同时将非阻塞静默预检 `fixed_prefill_hmx_prepare_destroy()` 纳入 `fixed_prefill_busy()` -> `fixed_block_busy()`，既满足严格逆序释放契约（`BVrdb`），又保证任意清理步骤失败后均可幂等重试而无双解锁/双释放。

---

## Delta 2：Commit Outcome 与 Engine Health 强分离（`DECODER_BLOCK_ENGINE_FAULT`）

- **拟更新目标**：`npu-runtime-engineer` / `npu-verification-engineer` 错误恢复与客户端状态机规范
- **证据类型**：`RAW` + `REPLAY`（`test_fixed_service.sh` 中 `FIXED_READ_KV_TRANSACTION PASS`、`r10_host_contract_probe.py` clean+mutation）
- **核心发现**：
  1. 「确认未提交 KV（`length == expected`）」不等同于「底层引擎健康可重试」。T512 投影期间触发 DMA 故障后，虽然 KV 长度未推进，但引擎已处于故障态，继续执行 T1 或下一次 T512 可能踩踏未静默的 VTCM/DMA 资源。
  2. 引入独立状态码 `DECODER_BLOCK_ENGINE_FAULT = 8`（DSP）与 `DECODER_BLOCK_FIXED_CALL_ENGINE_FAULT = 5`（Host），DSP 在 T1、T512、ACTPAR 入口于触碰工作区前统一拦截，Host 批量封装层对 `UNKNOWN` 与 `ENGINE_FAULT` 均自动置位 `poisoned = 1`，强制重建会话而非静默重试。

---

## Delta 3：真实目标 ISA 差分测试替代 FAKE No-op 回归（HVX Activation Packing）

- **拟更新目标**：`hvx-kernel-engineer` / `npu-verification-engineer` 向量内核验收准则
- **证据类型**：`RAW`（`build/r12-phase1-20261220/test_actpar_v73.py`，`hexagon-clang -mcpu=hexagonv73 -mhvx -mhvx-length=128B` + `hexagon-sim --mv73`）
- **核心发现**：
  1. 编译期 `FIXED_PREFILL_FAKE_PIPELINE` 的空操作测试无法覆盖真实 HVX128B 向量指令、Lo/Hi 平面布局与越界写风险。
  2. 对真实 `store_rows / load_activation_rows / load_activation` 进行 Hexagon v73 目标编译与 `hexagon-sim --mv73` 差分回放（覆盖 `K=896/4864`、完整/部分/多 tile 行数、极值码点、`0xA5` 哨兵保护，并注入缺 worker 与换平面变异）可作为低成本、高置信度的目标 ISA 门禁。

---

## Delta 4：`SWIGLU_VTCM_LUT`（128 KiB VTCM 驻留 LUT + `Q6_vgather_ARMWw` + `Q6_Vh_vdeal_Vh`）精确加速模式

- **拟更新目标**：`hvx-kernel-engineer` / `vtcm-memory-planner` / `block-optimization` 高效查表模式（候选 Recipe，待维护者审定）
- **证据类型**：`RAW`（QCS8550 真机双工作点 2×ABBA + 连续 short/long Decode + 正式 `summarize.py` `short/long` 6/6 数值门禁 `PASS` + `diag-actpar-swiglu-vtcm-summary.json`）
- **独立定级**：性能收益与数值精确性 `PASS`，但**仍为显式宏控实验候选（`R11-P1-04: BLOCKED`，正式 `summarize.py` `build=FAIL` / `bundle=FAIL` / `acceptance=FAIL`；60s 持续负载非热稳态）**。
- **核心发现**：
  1. 16-bit 精确 LUT（`65536 × 2 B = 128 KiB`）从 DDR/L2 逐元素标量查表在 T512 SwiGLU 中占总耗时的 ~60%（`11.83 ms` 中约 `7 ms`）。
  2. 将该 LUT 驻留于 VTCM（仅占 8 MiB VTCM 的 1.6%，加 `4×128 B` 每 worker scratch 共 `131,584 B`）并使用 `Q6_vgather_ARMWw` 向量聚集查表，**必须配合 `Q6_Vh_vdeal_Vh` 还原偶/奇交错半字顺序，并在冷回退路径（`needs_fallback`）将查表结果写回栈上 `silu_lanes`**，方可保证与独立 Scalar Oracle `100%` 逐字节一致。
  3. 实测收益（全部 `288/288` EXACT，零精度损失）：
     - `SWIGLU` 诊断耗时：`11.828 ms -> 5.266 ms`（`2.25×`），单样本 `lookup_max` 由 `0.1355 ms -> 0.0059 ms`（`23×`）。
     - `MAX` 2×ABBA T512 P50：`69.132 ms -> 62.107 ms`（`-7.024 ms / -10.16%`, `400/400`）；60s 短窗连续负载全窗 P50 `60.773 ms`（P99 `65.096 ms`，期间 `NSP` 仍以 `+5.24°C/min` 爬升至 `47.9°C`，非热稳态）。
     - `TURBO` 2×ABBA T512 P50：`76.139 ms -> 69.776 ms`（`-6.363 ms / -8.36%`, `400/400`）；60s 短窗连续负载全窗 P50 `67.611 ms`（P99 `74.291 ms`，期间 `NSP` 仍以 `+4.04°C/min` 爬升至 `45.9°C`，非热稳态）。
  4. **持续负载与热监控证据口径教训**：（a）60s 短窗持续负载若温升斜率仍显著为正（如 `> 4°C/min`）或出现 USB 供电状态切换，**不得冠以“热稳态”标签**，必须按原始 `start_ns` 分窗并报告温度斜率与供电变化；（b）通过主机侧 `adb shell` 轮询的热遥测实际有效间隔约 `3.3–3.7s`（~0.3 Hz），且在 `MAX Decode` 期间发生 `48.89s` 采样空洞（仅 `5` 个样本），**不得按完整 1 Hz 热监控验收**；后续需改为设备端本地采样器以保障真实 1 Hz 连续热监控。
