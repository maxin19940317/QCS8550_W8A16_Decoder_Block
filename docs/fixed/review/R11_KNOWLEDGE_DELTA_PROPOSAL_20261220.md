# Knowledge Delta — R11 / V0.2.0 提案（待维护者审批）

- **对应交接报告**：`docs/fixed/review/R11_EXECUTION_HANDOFF_20261220.md`（2026-12-20）
- **维护者审批状态**：**PROPOSED**（严格遵守不经批准不修改 `.agents/` 正式 Skill Library、不晋级默认路径、不放宽任何门禁）

---

## 1. 新增稳定工程知识（L1 提案）

1. **HVX `Q6_vgather_ARMWw` 驻留 VTCM 查表契约（OBSERVED / RAW）**：
   - 当 64K-entry `uint16_t` 查表（`128 KiB`）导致多 worker 标量查表占算子 `~60%` 耗时时，将该只读表一次性驻留 VTCM（占用 `128.5 KiB / 8 MiB`）并使用 `Q6_vgather_ARMWw`（32-bit byte offset pair）+ 1 周期 `Q6_Vh_vdeal_Vh` 解交错，可在 **100% 保持精确 Scalar Oracle 与零近似误差** 的前提下实现 `2.26×` SwiGLU 加速（`11.828 → 5.228 ms`，整层 T512 `-6.513 ms`）。
   - **关键陷阱（由精确 Oracle 立即捕获）**：`Q6_vgather_ARMWw` 输出奇偶交错，须 `Q6_Vh_vdeal_Vh` 恢复线性 `0..63` 序；且当动态守卫触发冷路径标量 fallback 时，必须把 `vl` 写回 fallback 输入缓冲，否则冷路径读到未初始化栈。
2. **DMA 错误静止态与资源隔离（STATIC / REPLAY-HOST）**：
   - Hexagon SDK 6.6.0.0 unsigned PD 未导出用户态 `dmsyncht` 复位。若 `Q6_R_dmwait()` 返回非 `IDLE` 或 `desc->dstate != COMPLETE`，不得假定引擎已停止访问内存；必须置 `FAILED_UNDRAINED` 中毒态并在 `destroy` 中隔离（跳过释放）VTCM、描述符与权重缓冲区，避免硬件 DMA UAF。
3. **Host 回复状态白名单与 `CLOSE_UNKNOWN` 隔离（REPLAY-HOST）**：
   - 非 OK 业务拒单必须同时通过“文档化状态白名单 + 服务端精确非 OK 信封（`backend==0 && workers==0`）+ `length==expected`”三重校验，未定义状态（如 `999`）必须归类 `UNKNOWN` 并自动中毒；`release` 成功但 `close` 失败须进入 `CLOSE_UNKNOWN` 态，禁止后续重试再次 `release`。

---

## 2. 候选 Recipe 提案（L2，未晋级通用规则）

- **提案新增 `knowledge/kernel-recipes/hvx-swiglu-vtcm-vgather.md`（候选）**：
  - 适用范围：QCS8550 Hexagon v73 unsigned PD、`qnn_aligned_fixed_a16_v1`、`FFN_GROUP=4`、4 worker、`SWIGLU_OPT + SWIGLU_HVX + SWIGLU_INTEGER + SWIGLU_PARALLEL`。
  - 资源增量：`+131,584 B` VTCM（`128 KiB` 表 + `4×128 B` per-worker scratch），主栈 `+0 B`，worker 栈 `+80 B`（`3320/4096 B`）。
  - 实测收益（RAW 2x ABBA，`288/288` EXACT）：单因子 `71.157 → 64.644 ms`（`-6.513 ms`，`400/400`）；叠加 `PROJ_ACT_PARALLEL` 达 `62.082 ms`（`-6.676 ms`，`400/400`）。
  - 待补证据：独立 `short/long` 连续 Decode 回归与 `MAX/TURBO` 持续热稳态。

---

## 3. 实验账本追加提案（L3，`experiment-ledger.jsonl` 候选条目）

| ID | Control vs Candidate | 证据与实测 | 决定 |
|---|---|---|---|
| `R11-TURBO-DMA-SYNC` | `TURBO+COPY4` vs `TURBO+DMA_SYNC` (`n=20/arm`, T512) | RAW `91.170 → 79.382 ms` (`-11.788 ms`, `400/400`, `288/288` EXACT) | **RETAIN（独立 TURBO 基线）** |
| `R11-MAX-DMA-SYNC-HARDENED` | `MAX+COPY4` vs `MAX+DMA_SYNC` (含 P1-01/02/03 加固) | RAW `80.813 → 71.527 ms` (`-9.285 ms`, `400/400`, `288/288` EXACT) | **RETAIN（零退化确认）** |
| `R11-ACT-PARALLEL` | `MAX+DMA_SYNC` vs `+PROJ_ACT_PARALLEL` (`n=20/arm` + Decode) | RAW T512 `71.309 → 68.440 ms` (`-2.870 ms`, `396/400`); short `-0.011 ms`; long `+0.241 ms` | **RETAIN（opt-in 候选）** |
| `R11-SWIGLU-VTCM-LUT` | `MAX+DMA_SYNC` vs `+SWIGLU_VTCM_LUT` (`n=20/arm`) | RAW T512 `71.157 → 64.644 ms` (`-6.513 ms`, `400/400`, `288/288` EXACT); `SWIGLU 11.83 → 5.23 ms` | **RETAIN（opt-in 候选，待补 Decode/持续）** |
| `R11-ACTPAR-SWIGLU-VTCM` | `+ACT_PARALLEL` vs `+ACT_PARALLEL+SWIGLU_VTCM_LUT` | RAW T512 `68.758 → 62.082 ms` (`-6.676 ms`, `400/400`, `288/288` EXACT); paired `68.631 ms` | **RETAIN（探索性组合候选）** |

---

## 4. 项目状态更新提案（L4）

- 冻结基线：`MAX/MASK + DMA_SYNC` **`71.461224 ms`**（R11 加固后 `71.527 ms`），`TURBO/MASK + DMA_SYNC` **`79.382 ms`**，回退基线 `MAX/MASK + COPY4` `80.870521 ms`，`DMA_ASYNC` 维持 `REJECT`。
- 70 ms P50 探索目标已在单层 T512 上被两个正交、100% 精确的 opt-in 候选独立突破：`+PROJ_ACT_PARALLEL`（`68.440 ms`）、`+SWIGLU_VTCM_LUT`（`64.644 ms`），组合达 **`62.082 ms`**（连配对 `T512+T1` 亦达 `68.631 ms`）。
- 生产发布仍维持 **`BLOCKED`**，直至关闭 `R10-P1-04`（17 节点真实 HTP dump、运行时栈高水位、独立 CDSP 功耗与产品热验收）并完成维护者审批。
