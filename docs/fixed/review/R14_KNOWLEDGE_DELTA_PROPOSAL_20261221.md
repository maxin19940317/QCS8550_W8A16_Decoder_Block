# R14 Knowledge Delta — PROPOSED（待维护者审批，未合入）

- **Maintainer decision**：`PROPOSED`（禁止自动修改 `.agents/` Skill Library 或生产默认宏）
- **目标**：NPU Skill Library V0.2.0
- **证据来源**：[R14_EXECUTION_HANDOFF_20261221.md](file:////wsl.localhost/Ubuntu-20.04/home/maxin/Code/QNN/QCS8550_W8A16_Decoder_Block/docs/fixed/review/R14_EXECUTION_HANDOFF_20261221.md)、`build/r14-phase1-20261221/` 与 `build/r14-phase2-20261221/` 原始 JSON/TSV 证据。所有数值仅绑定 QCS8550 / SM8550（`kalama`，`soc_id=603`，Hexagon v73）单层 W8A16 decoder block，不外推至其他硬件或整模型吞吐。

---

## 1. 新增知识与 Recipe 更新提案

1. **Runtime / Lifecycle：四层 `BUILDING / READY / CLEANUP_PENDING` 事务契约与非冗余回滚**（`REPLAY` + `STATIC`）
   - 在嵌套构造链（`HMX -> Prefill -> Projector -> Block -> Session`）中，若任一底层 `create()` 内部发生资源获取成功后的配置失败且回滚清理失败，**必须在当前层保留 `*out` Owner 并置位 `CLEANUP_PENDING`**，向上逐层透传至 Session `release()` 重试，严禁丢弃唯一指针。
   - **非冗余回滚原则**：当子层 `create()` 已执行一次失败清理并显式置位 `CLEANUP_PENDING` 时，父层 `create()` 的 `failed:` 路径应检测 `child_cleanup_pending()` 并直接保留 Owner，**不得在同一次 `load()` 内重复调用 `child_destroy()`**，否则会误吞瞬态故障计数器或造成非幂等清理。
   - 配套 6 项 Mutation 门禁（含 `IGNORE_ROLLBACK_UNLOCK`、`DROP_HMX/PREFILL/BLOCK_FAILED_CREATE_OWNER`）可稳定捕获静默丢弃 Owner 的回归。

2. **VTCM / Hardware Resource：QCS8550 `HAP_compute_res_query_VTCM` `4 MiB` 页步进悬崖与单 HMX 上下文准入**（`RAW` 真机实测）
   - 在 QCS8550（`8,388,608 B` 总 VTCM）上实测 `HAP_compute_res_query_VTCM` 证明：当会话规划 VTCM 处于 `(2 MiB, 4 MiB]`（`Base = 2,810,368 B`、`QK_VTCM_LUT = 2,876,416 B`）时，QuRT 按 `4 MiB` 页粒度分配，加载后系统仍剩余 **`4,194,304 B`（`4.000 MiB`）**可用 VTCM；一旦跨越 `4.000 MiB`（`PROJ_QKVO_VTCM = 4,645,376 B`），系统剩余可用 VTCM 直接归 **`0 B`**，在会话全生命周期独占全片 8 MiB VTCM。
   - 因此，评估驻留优化必须同时核算**规划字节数**与**实测 `vtcm_avail_bytes` 页边界跨跃代价**，而非仅看线性容量算术。
   - 同时，由于 `fixed_prefill_hmx_create` 在 `load()` 阶段持有单 HMX 上下文（`hmx_param=1`），实测无论 `Base` 还是 `PROJ_QKVO_VTCM`，跨进程多 PD 与同进程多 Session 的并发准入上限均为 `1`（第 2 会话稳定返回 `DECODER_BLOCK_RESOURCE=3`）。

3. **HVX / VTCM Gather：按查表尺寸、并发工作集与页边界实证决策（非“小于 L1D 一律禁用 VTCM”绝对律）**（`RAW` + `REPLAY`）
   - 对比三组同硬件实测数据：
     - `SWIGLU_VTCM_LUT`（`128 KiB = 4× L1D`）：MAX `-6.867 ms`（R12 `RETAIN`）；
     - `QK_VTCM_LUT`（`64 KiB = 2× L1D`，3 个并发 HVX Worker 伪随机查表，且 `+64.5 KiB` 不跨 `4 MiB` 页边界）：MAX `-0.767 ms`（`-1.23%`，`295/400`）、TURBO `-1.184 ms`（`-1.69%`，`345/400`）、`QK_WORK` `-0.844 ms`（`-11.76%`）、持续负载 P50 `-0.780 ms` / P99 `-1.859 ms`（R14 `RETAIN` 实验候选）；
     - `SOFTMAX_VTCM_LUT`（有效表长 `8.77 KiB < 32 KiB L1D`）：MAX `+0.452 ms`（R13 `REJECT`）。
   - 保持精确查表契约与全索引 `hit_bitmap == N`（SwiGLU `65,536/65,536`，QK `32,768/32,768`）+ 乘法前原始码值校验 + 独立边界向量 + 生产内核 Mutation 验证。

4. **Performance / Compiler：手写循环常量外提与 HVX 树归约在冷路径上的负收益案例**（`RAW`）
   - `RMS_FALLBACK_OPT`（用 5 级 `Q6_V_vror_VR` 树归约替代 `rms_fallback_32` 内的 256B 栈拷贝 + 外提结构体字段）：MAX `62.2968 -> 62.6348 ms`（`+0.338 ms`，`118/400`）-> **`REJECT`**（2.02% fallback 占比下瓶颈为 `42,412` 次标量 IEEE-754 `double` 计算，热路径寄存器压力反而增加）。
   - `AV_ROW64_OPT`（在 `av_epilogue_hvx_tile_rows` 64 行循环外手写外提 11 个 HVX 常量向量）：MAX `62.3795 -> 62.1807 ms`（`-0.199 ms`，`256/400`，噪声带内）-> **`REJECT`**。

5. **Power / Telemetry：统一 `CLOCK_MONOTONIC` + `TIMER_ABSTIME` 锁相 `1.000 Hz` 采集规范**（`RAW`）
   - 用独立编译的 C 采集器（`clock_gettime(CLOCK_MONOTONIC)` + `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME)`）替代 shell `sleep 1` + `/proc/uptime`，在 6 组持续负载中实现 `0.000000 s` 时钟域偏移、`98.54%–100.00%` 直接窗口重叠、`1.0000 Hz`（`med_dt = 1.000000–1.000066 s`，`max_dt <= 1.004044 s`）、`0` read error、`0` missed deadline。
   - 同时保留诚实边界：USB 充电状态（`Charging / Not charging`）下电池功率读数不得等同于电池供电稳态能耗证明。

---

## 2. 实验账本更新提案（Ledger Proposals）

| 实验 | 决定 | 证据类型 | 关键实测数据（单一冻结快照，288/288 EXACT） |
|---|---|---|---|
| `r14-turbo-base vs r14-max-base`（同配置 Base 工作点） | `OBSERVED` | `RAW` 2×ABBA | `69.822865 -> 62.313750 ms`（`-7.509115 ms / -10.755%`，`400/400`） |
| `r14-max-base vs r14-max-qk-vtcm`（`QK_VTCM_LUT`） | **`RETAIN`（实验候选）** | `RAW` 2×ABBA + Profile + Sustained | MAX `-0.767187 ms`（`62.248620 -> 61.481432 ms`，`295/400`）；`QK_WORK` `-0.8441 ms`；`vtcm_avail` 保持 `4.000 MiB`；持续 P50 `61.732 ms` / P99 `63.557 ms` |
| `r14-turbo-base vs r14-turbo-qk-vtcm`（`QK_VTCM_LUT`） | **`RETAIN`（实验候选）** | `RAW` 2×ABBA | TURBO `-1.183594 ms`（`70.222683 -> 69.039088 ms`，`345/400`） |
| `r14-max-base vs r14-max-qkvo-vtcm`（`PROJ_QKVO_VTCM`） | **`REJECT`** | `RAW` 2×ABBA + `query_VTCM` | MAX `-0.599973 ms`（`329/400`），TURBO `-0.429896 ms`（`221/400`），但 `vtcm_avail_bytes: 4 MiB -> 0 B` |
| `r14-max-base vs r14-max-rms-opt`（`RMS_FALLBACK_OPT`） | **`REJECT`** | `RAW` 2×ABBA | MAX `+0.338047 ms`（`62.296771 -> 62.634817 ms`，`118/400`） |
| `r14-max-base vs r14-max-av-row64`（`AV_ROW64_OPT`） | **`REJECT`** | `RAW` 2×ABBA | MAX `-0.198881 ms`（`62.379531 -> 62.180650 ms`，`256/400`，噪声带内） |
| 四层构造/清理矩阵 + 6 Mutation + 真机并发仲裁 | **`RETAIN`** | `REPLAY` + `RAW` | ASan+LSan `PASS` + `6/6` Mutation；QCS8550 多 PD/多 Session/跨线程防护 `PASS` |
| 65,536/65,536 Gather 全索引 + 8 Mutation | **`RETAIN`** | `REPLAY` (v73 sim) | `unique_1a/1b/kernel=65536`, `unique_qk=32768`，`8/8` Mutation 全捕获 |
| Formal `--scenes short long` + `summarize.py` | **`RETAIN`（门禁闭环）** | `RAW` | `bundle=PASS`，6 数值 + 2 重复 `PASS`，`build=FAIL` / `acceptance=FAIL` 真实保留 |

---

## 3. 准入条件

本提案仅作待维护者审核的 Knowledge Delta；合入 `.agents/` Skill Library 前需经维护者逐项复核原始 JSON/TSV 证据并明确批准，禁止未经批准自动修改正式 Skill 或晋级生产默认路径。
