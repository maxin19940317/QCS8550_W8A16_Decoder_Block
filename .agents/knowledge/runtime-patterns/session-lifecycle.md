# 会话、发布与事务所有权（R10–R14 加固版）

1. **Host 侧可恢复状态机（`fixed_call.h`）**：显式定义 6 种状态 `CLOSED / OPEN / READY / POISONED / RELEASE_PENDING / CLOSE_UNKNOWN`，将提交确定性与引擎健康度解耦：
   - `OK`：已提交、输出已拷贝、长度已推进、引擎健康。
   - `REJECTED`：白名单内的 fixed 路线业务拒绝（`ARGUMENT`、`NONFINITE`、`RESOURCE`、`FORMAT`），且满足精确非 OK 响应包络（`backend == 0`、`workers == 0`、`length == expected`）；引擎保持健康。
   - `ENGINE_FAULT`：已证实未提交（`length == expected`）的终止性加速器/DMA/生命周期故障 -> 将客户端置为 `POISONED` 并通过 `release()` 重试拆解（严禁重试计算！）。
   - `UNKNOWN`：传输错误、未识别状态（不在白名单内！）或畸形包络 -> 提交状态未知 -> 将客户端置为 `POISONED`；严禁按旧 `expected` 盲目重试。
2. **DSP 侧 4 层所有权与无冗余回滚（`R13-P1-01` 已于 R14 闭环）**：
   - 在 `HMX -> Prefill -> Projector -> Block -> Session` 间维护显式 `BUILDING / READY / CLEANUP_PENDING` 生命周期。
   - 硬件资源获取成功后立即记位（如 `HAP_compute_res_hmx_lock` 成功后立即置 `h->locked = 1`），仅在确认 `HAP_compute_res_hmx_unlock == 0` 后才清位；回滚失败时转入 `CLEANUP_PENDING`。
   - 若任一 `create()` 失败且其清理失败，保留 `*out` 于 `CLEANUP_PENDING` 状态并向上无冗余传递（父层检查 `child_cleanup_pending()`，而非在单次 `load()` 中反复调用 `child_destroy()`），确保 `service_fixed.c` 保留句柄以供可重试的 `release()` 清理。
   - 严禁销毁清理尚未完成的所有者（`FAILED_UNDRAINED`、下电失败或解锁失败）。
3. **QCS8550 真机并发与准入实测（`R14` `RAW` 观测）**：
   - `service_fixed.c` 在 `load()` 时绑定 `owner_thread`；非持有 Host 线程调用会被拒绝（`rpc_rc=-2147482611`），且不破坏持有会话。
   - 由于 `fixed_prefill_hmx_create` 在 `load()` 期间持有 QCS8550 唯一的 HMX 上下文（`hmx_param=1`），同 PD 多会话与双进程多 PD 的已加载会话准入上限均为 `1`；第 2 个会话干净返回 `DECODER_BLOCK_RESOURCE (3)` 并无泄漏关闭。
   - 已通过 ASan+LSan 4 层矩阵 + 6 项变异测试（`R14`）、TSan（冻结快照 `199/199`）及 QCS8550 真机 `target_concurrency_vtcm_probe` 验证。
