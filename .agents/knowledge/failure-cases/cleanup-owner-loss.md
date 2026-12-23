# 清理与回滚路径资源 Owner 丢失（`cleanup-owner-loss`）

## 状态与结论

- **分类与决定**：`CORRECTNESS / LIFECYCLE`（R11、R12、R13 持续暴露，已于 R14 闭环修复）
- **工程处置**：强制保持显式 4 层生命周期状态机与事务化所有权语义，严禁销毁未确认静默的资源 Owner。

## 现象与根因

历史缺陷演进链如下：

1. **R11**：DMA 处于 `FAILED_UNDRAINED` 状态时析构函数仍释放了 owner，在硬件静默未获证明前丢失资源所有权。
2. **R12**：`destroy()` 期间 HMX 下电失败仍清空状态并释放 owner（`DMA IDLE != all resources cleaned`）。
3. **R13（`R13-P1-01`）**：`fixed_prefill_hmx_lock` 仅在 `hexkl_micro_hmx_setup_acc_read_int32` 成功后才置位 `h->locked = 1`；若 setup 失败且回滚 `HAP_compute_res_hmx_unlock` 也失败，`h->locked` 仍保持 `0`。同时 `HMX / Prefill / Projector / Block` 各层 `create()` 失败路径忽略了非零 `destroy()` 返回值并丢弃了唯一指针。

## 复现条件与修复不变量

R14 修复方案与核心不变量：

- 建立显式 4 层 `BUILDING / READY / CLEANUP_PENDING` 生命周期（`HMX -> Prefill -> Projector -> Block -> Session`）。
- 调用 `HAP_compute_res_hmx_lock` 成功后立即置位 `h->locked = 1`；仅当 `HAP_compute_res_hmx_unlock == 0` 时清零，否则转入 `CLEANUP_PENDING`。
- 任一 `create()` 失败且清理失败时，将 `*out` 保留在 `CLEANUP_PENDING` 状态，并无冗余地向上传播至 `service_fixed.c`，供后续 `release()` 重试清理。
- 对处于 `CLEANUP_PENDING` 状态的实例拒绝一切计算请求，返回 `DECODER_BLOCK_ENGINE_FAULT` 且不提交 KV。

## 证据来源

- `docs/fixed/review/（仓库归档）`
- `docs/fixed/review/（仓库归档）`
- `docs/fixed/review/（仓库归档）`
- `docs/fixed/review/（仓库归档）`

## 防复发门禁

- 4 层 `constructor-fail × cleanup-fail` 故障矩阵须在 ASan+LSan 下全量通过。
- 必须通过 6 项 Mutation 门禁：`FREE_UNDRAINED_OWNER`、`IGNORE_POWER_OFF`、`IGNORE_ROLLBACK_UNLOCK`、`DROP_HMX/PREFILL/BLOCK_FAILED_CREATE_OWNER`。
