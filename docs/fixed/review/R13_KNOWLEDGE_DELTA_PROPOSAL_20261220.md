# R13 Knowledge Delta Proposal（2026-12-20）

- **Proposal ID**：`KD-R13-20261220`
- **Maintainer decision**：`PROPOSED`（待维护者审核批准；**本轮未自动修改 `.agents/` Skill Library 或正式规范/门禁**）
- **Scope**：SM8550 / QCS8550（Hexagon v73）`qnn_aligned_fixed_a16_v1` 路线
- **Evidence Basis**：`docs/fixed/review/R13_EXECUTION_HANDOFF_20261220.md`、`build/r13-phase1-20261220/`、`build/r13-phase2-20261220/`

---

## Delta 1（新负例 / 适用边界）：VTCM Gather 仅在 LUT 工作集超出 L1D 容量（> 32 KiB）时收益——`SOFTMAX_VTCM_LUT` 实证 `REJECT`

- **拟更新目标**：`hvx-kernel-engineer` / `vtcm-memory-planner` / `block-optimization`（作为 `swiglu-vtcm-gather.md` Recipe 的硬性适用边界与负例 `FC-R13-01`）
- **证据类型**：`RAW`（QCS8550 真机双工作点 2×ABBA + 诊断采样 + 真实 `fixed_t512.bin` 表长测量 + Hexagon v73 VTCM `66/66` 差分）
- **核心发现**：
  1. 在 `fixed_t512.bin` 上，Softmax 变长指数表真实长度为 **`exp_entries = 4,492`（仅 `8,984 B` = `8.77 KiB`）**，且热点 delta 高度集中在 `< 2 KiB` 内，完全常驻 Hexagon v73 的 `32 KiB` L1D 缓存。
  2. 将该表迁移至 VTCM 并采用 `Q6_vgather_ARMWw` + `Q6_Vh_vdeal_Vh` + 向量求和后，虽然 v73 VTCM 仿真 `66/66` 与真机 `288/288` 均 `100%` 逐字节精确一致，但 QCS8550 真机单因素 2×ABBA 实测：
     - `MAX`：`62.299 -> 62.751 ms`（**`+0.452 ms`**, `128/400`）；诊断 `SOFTMAX_WORK` 由 `6.3956 -> 6.6404 ms`（`+0.245 ms`）。
     - `TURBO`：`70.474 -> 70.352 ms`（`-0.122 ms`, `204/400`，噪声内持平）。
  3. **经验法则（条件约束）**：不要将 SwiGLU（`128 KiB` 表 > `32 KiB` L1D，VTCM Gather 收益 `-7.02 ms`）的 VTCM Gather 模式无条件迁移到工作集 `< 32 KiB` 的热点 LUT（如 Softmax `8.98 KiB` 表）。实施前必须先测实际 `entries * sizeof(elem)` 与工作集局部性，仅当标量查表存在真实 L1D/L2 缓存缺失时才适用 VTCM Gather。
  4. **补充负例 `FC-R13-02`（`AV_EPILOGUE_OPT` `REJECT`）**：手工将 `av_lut_row` 中 `floor(multiplier * 0x1p40)` 外提并作为 64-bit 参数传入，真机 2×ABBA 反升 `+0.317 ms`（`62.296 -> 62.613 ms`, `138/400`, `288/288` EXACT），说明 `hexagon-clang -O2` 已自动内联与外提，新增传参反而增加寄存器压力。

---

## Delta 2：多阶段硬件资源清理状态机（DMA + HMX Lock + Compute Res + HMX Power）与幂等重试

- **拟更新目标**：`npu-runtime-engineer` / `npu-verification-engineer`
- **证据类型**：`STATIC + REPLAY`（`build/r13-phase1-20261220/test_r12_p1_01_cleanup.py`，4 阶段串联失败重试 + `FREE_UNDRAINED_OWNER` & `IGNORE_POWER_OFF` 双变异）
- **核心发现**：
  1. DMA `IDLE` 不等同于其余硬件资源清理成功：`HAP_compute_res_hmx_unlock`、`HAP_compute_res_release` 与 HMX `power(h, 0)`（`HAP_power_set`）均可能独立失败。
  2. 析构函数必须按阶段逐项检查返回码，仅在某阶段成功后清零对应状态位（`locked` / `context` / `powered`），任一阶段失败立即返回 `-1` 且绝不释放 Owner `h` 与子缓冲，从而保证上层 `RELEASE_PENDING` 下的后续重试严格幂等（不重复解锁、不重复释放、不丢失 `HAP_power_set` context 指针）。

---

## Delta 3：显式 `worker_idx` 槽位与真实 Hexagon v73 VTCM 仿真门禁

- **拟更新目标**：`hvx-kernel-engineer` / `vtcm-memory-planner` / `npu-verification-engineer`
- **证据类型**：`RAW`（`test_swiglu_vtcm_gather_v73.py` 与 `test_softmax_vtcm_gather_v73.py`，使用 `(__rdcfg(0x038)<<16)` + `add_translation_extended` 映射真实 256 KiB v73 VTCM 页）
- **核心发现**：
  1. 绝不可用 `first / local_rows` 隐式推算并发 worker 的 VTCM scratch 槽位（在非均匀行数如 `rows=5` 下会产生 `[0,2,3,0]` 槽位碰撞）；必须由调度器传入显式 `worker_idx` 并校验边界与 128B 对齐，同时在 C 源码层面加 `#error` 编译期宏冲突检查。
  2. 在 `hexagon-sim --mv73` 中通过 `(__rdcfg(0x038) << 16)` + `add_translation_extended(..., 8 /*256KB*/, ...)` + `SIM_ACQUIRE_HVX` 可直接构建真实 v73 VTCM 门禁，验证全 65536 索引 `Q6_vgather_ARMWw` + `Q6_Vh_vdeal_Vh`、`0xA5` 哨兵与多组变异测试。

---

## Delta 4：设备端本地单调时钟 1 Hz 热采样替代主机侧 `adb shell` 轮询

- **拟更新目标**：`npu-power-engineer` / `npu-performance-engineer`
- **证据类型**：`RAW`（`build/r13-phase2-20261220/r13-sustained-ondevice-1hz-summary.json`）
- **核心发现**：
  1. 主机侧逐次 `adb shell` 读取 thermal zone 在高占空比负载下会导致 3.3–3.7s 退化及高达 48.89s 的采样空洞；预缓存目标 thermal zone 路径并在设备端本地以 `/proc/uptime` 单调时钟每 1s 记录，可将全部 4 组持续负载的最大采样间隔稳定在 **`1.24–1.25s`**（`n=74 / 51 / 74 / 50`，`0` 读取错误），彻底消除采样空洞。
  2. 独立 12s `sysMonApp` 采集仍与全程持续负载分离，不得混作全程同步硬件计数器证明；90s 窗口内 `MAX` Prefill 仍存在 `+4.02°C/min` 温升，故仍诚实标注为短窗高占空比验证（多分钟无 USB 供电热平衡 `UNVERIFIED`）。
