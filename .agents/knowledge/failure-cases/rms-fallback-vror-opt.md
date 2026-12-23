# RMSNorm Fallback 路径 HVX `vror` 归约优化（`RMS_FALLBACK_OPT`）

## 状态与结论

- **分类与决定**：`PERF_REJECT`（R14）
- **工程处置**：维持 `REJECT`，保留原 `rms_fallback_32` 256B 栈存储路径。

## 现象与根因

- **实测结果**（QCS8550 MAX `2×ABBA`、单一冻结快照、288/288 `EXACT`）：
  - 端到端耗时 `62.296771 -> 62.634817 ms`（`+0.338047 ms / +0.543%`，`118/400`）。
  - `paired 68.8416 -> 69.3809 ms`（`+0.539 ms`，`110/400`）。
- **子剖面上下文**：专用诊断构建 `r14-diag-rms-subprofile` 实测 fallback lane 为 `42,412 / 2,097,152`（`2.0224%`），`exact_roots = 1024`，`median_crit_root_ms = 2.6932 ms`，`median_crit_fallback_ms = 2.1903 ms`。
- **根因结论**：在 `rms_fallback_32` 中用 5 次串行 `Q6_V_vror_VR` 置换与循环不变量外提替代 256B 栈存储，并未降低标量 IEEE-754 `double` fallback 的核心开销，反而造成端到端 wall time 回退。

## 复现条件与重开前提

- 仅当提出能够实质降低 `2.0224%` fallback 占比或消除标量 `double` 关键路径瓶颈的新算法/证明方案时，方可在单一冻结快照下重新执行 `2×ABBA` 评估。

## 证据来源

- `docs/fixed/review/（仓库归档）`

## 防复发门禁

- 针对极低占比冷路径（fallback）的微改须先评估其占关键路径的实际瓶颈，且必须以正式性能构建的 `2×ABBA` 端到端净收益作为合入门槛。
