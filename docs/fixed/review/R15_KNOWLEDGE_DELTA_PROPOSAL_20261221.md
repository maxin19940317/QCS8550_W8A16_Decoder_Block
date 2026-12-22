# R15 Knowledge Delta Proposal（待维护者审核 — `PROPOSED`）

> **治理声明**：本文件为待审核提案（`PROPOSED`），**未**未经维护者批准自动修改 `.agents/` 正式知识库（本轮仅执行了 R14 Review 显式授权的 `R14-P2-01` `profile_tsv.py` CLI 契约修复、`.agents/tests/test_tools.py`、`VALIDATION.md` 与探针硬化）。

---

## 1. 建议新增 Kernel Recipe

### KD-R15-01：4-Worker HVX Fused Narrow + `k_sums` + Parallel Commit（`DECODER_BLOCK_FIXED_T512_COMMIT_OPT`）
- **适用热点**：T512 Prefill `COMMIT` 阶段（原单线程 2,048 次标量 `fixed_narrow` + 65,536 次 `k_sums` 累加 + `917.5 KiB` `memcpy`，耗时 `2.714 ms`）。
- **核心做法**：利用 `HEAD == 64` 恰好等于 1 条 128B HVX `uint16_t` 向量，采用 `Q6_Vb_vpacke_VhVh`（注意：Hexagon v73 正确签名是 `Q6_Vb_vpacke_VhVh` 而非 `Q6_Vub_vpacke_VhVh`）+ `Q6_Vuh_vunpack_Vub` 融合 `k_sums` 归约，并将 `output` 拷贝切分至 4 个 worker 并行执行；**仅当全部 4 个 worker 返回 0 且 join 完成后**，才在主线程原子推进 `b->length = DECODER_BLOCK_BATCH`。
- **实测证据 (`RAW`)**：
  - `COMMIT` 阶段 p50：`2.714479 ms → 1.413594 ms`（`-47.92%`）。
  - 单因子 `2×ABBA` (`288/288 EXACT`)：MAX `-0.829324 ms (-1.356%)` 至 `60.340364 ms`；TURBO `-1.076900 ms (-1.575%)` 至 `67.309662 ms`。
  - 180s 持续 Prefill+Next：`p50=60.5919 ms`, `p99=62.6293 ms`, 0 热降频。

### KD-R15-02：Merged Single-Reduction HVX AV Epilogue（`DECODER_BLOCK_FIXED_T512_AV_REQUANT_MERGE`）
- **核心做法**：在 `av_epilogue_hvx_tile_rows` 中将原本两次独立的 5 步 `vror` 归约（`ovf` 与 `good`）合并为单次 5 步 `vror` 掩码归约，保留精确 `av_epilogue_row_scalar` 与 `av_row64_lane_repair` 回退路径。
- **实测证据 (`RAW`)**：
  - 单因子 MAX `2×ABBA` (`288/288 EXACT`)：`-0.468412 ms (-0.762%)`。
  - 叠加在 `COMMIT_OPT` 之上实测 MAX `-0.245754 ms (-0.406%)` 至 `60.269818 ms`（再次实证**绝不可将两项独立收益直接相加**）。

---

## 2. 建议新增 Runtime & Verification 规则

### KD-R15-03：QuRT `qurt_thread_join` 退出确认契约与 `CLEANUP_PENDING` 事务回滚
- **事实核实 (`STATIC`)**：Hexagon SDK `qurt_thread.h:864-891` 明确 `qurt_thread_join` 返回 `QURT_EOK` 或 `QURT_ENOTHREAD` 均证明线程已退出；其余错误码下线程可能仍在使用 `w->stack` 或信号量，必须保留 Owner 并置 `cleanup_pending = 1`，重试 `destroy()` 时依据 per-worker `state` 避免重复 post `start` 信号量。
- **Post-Commit Unlock 故障语义 (`DECODER_BLOCK_FIXED_HMX_PROJ`)**：当单步 `run_one` 已提交（`b->length == expected + 1`）但随后 `hmx_unlock` 失败时，必须诚实返回 `DECODER_BLOCK_OK` 同时将 `b->lifecycle` 置为 `FIXED_BLOCK_CLEANUP_PENDING`，确保后续任何调用立即返回 `DECODER_BLOCK_ENGINE_FAULT` 且不推进 `length`。

### KD-R15-04：Hexagon v73 模拟器独立生产流水线验证技巧
- 在 `hexagon-sim --mv73` 上直接测试包含 HVX `Q6_vgather_ARMWw` 的生产代码文件时：
  1. 必须使用 `add_translation_extended(..., size=8, cache=15, ...)` 映射真实 VTCM 页，并调用 `SIM_ACQUIRE_HVX` + `SIM_SET_HVX_DOUBLE_MODE`；
  2. 编译大文件时务必传递 `-fno-vectorize -fno-slp-vectorize -ffunction-sections -fdata-sections -Wl,--gc-sections`，避免 LLVM 19 自动向量化停滞；
  3. `hexagon-sim` 默认以 exit code `0` 退出，Mutation 门禁必须断言目标程序输出明确失败诊断且不包含 `PASS` 标记。

---

## 3. 实验台账建议追加条目（`evidence/experiment-ledger.jsonl`）

| Variant | Decision | Evidence | Key Metric (MAX T512 P50) |
|---|---|---|---|
| `DECODER_BLOCK_FIXED_T512_COMMIT_OPT` | `RETAIN` | `RAW` (`2×ABBA`, `288/288 EXACT`) | `61.169688 → 60.340364 ms` (`-0.829 ms`, `-1.356%`) |
| `DECODER_BLOCK_FIXED_T512_AV_REQUANT_MERGE` | `RETAIN` | `RAW` (`2×ABBA`, `288/288 EXACT`) | `61.465807 → 60.997395 ms` (`-0.468 ms`, `-0.762%`) |
| `COMMIT_OPT + AV_REQUANT_MERGE` (Combo) | `DEFER` | `RAW` (`2×ABBA`, `288/288 EXACT`) | `60.515572 → 60.269818 ms` (`-0.246 ms`; 待补独立并发/Formal) |
