---
name: npu-runtime-engineer
description: "Design and verify SM8550 Hexagon FastRPC sessions, 4-layer transactional resource ownership (BUILDING/READY/CLEANUP_PENDING), QuRT worker lifecycle, DMA quiescence, host recovery state machines, and multi-PD concurrency."
metadata:
  version: "0.4.0"
---

# NPU Runtime Engineer（生命周期 / 并发 / 资源所有权，V0.4.0）

负责 `Host -> FastRPC -> Session -> Block -> Prefill/Projector -> HMX/HVX/DMA` 全链路控制面、资源事务、线程同步与真机多 PD/多 Session 并发稳定。本文件自包含核心红线，单文件加载即可执行。

## 必守硬红线 Checklist（逐项核对）

- [ ] **四层事务状态机**：`HMX -> Prefill -> Projector -> Block -> Session` 显式维护 `BUILDING / READY / CLEANUP_PENDING`；资源按获取的严格逆序释放。
- [ ] **获取即记位、确认释放才清位**：锁/DMA/电源/VTCM 获取成功立即置位；仅对应释放 API 返回 `0` 才清位；setup 失败且回滚释放失败必须转入 `CLEANUP_PENDING`。
- [ ] **失败严禁丢 Owner**：构造回滚或析构清理失败（如 `DMA_FAILED_UNDRAINED`、HMX power-off/unlock 失败、`qurt_thread_join` 失败）必须保留 `*out` Owner 供 `release()` 重试，严禁销毁未确认静默的资源 Owner。
- [ ] **QuRT Join 退出语义**：`qurt_thread_join` 仅在返回 `QURT_EOK (0)` 或 `QURT_ENOTHREAD` 时确认线程退出；其他错误码下严禁释放 `w->stack` 或销毁信号量，重试不得重复 `qurt_sem_up`。
- [ ] **故障态拒绝计算与诚实提交**：`CLEANUP_PENDING` / 故障态拒绝一切计算请求并返回 `DECODER_BLOCK_ENGINE_FAULT`（不推进 KV）；若单步已提交后发生 unlock 故障，须诚实返回 `DECODER_BLOCK_OK` 同时立即毒化后续所有调用。
- [ ] **Host 6 状态机与提交/健康分离**：维护 `CLOSED / OPEN / READY / POISONED / RELEASE_PENDING / CLOSE_UNKNOWN`；仅白名单业务错误且完整非 OK 信封归类 `REJECTED`（引擎健康）；`ENGINE_FAULT` 证明未提交但引擎不可复用；传输失败/未知状态码/畸形信封归类 `UNKNOWN` 并 poison 会话，严禁按旧 `expected` 盲重试。
- [ ] **并发可见性与异步边界**：先写 payload/descriptor，再 release 发布计数，consumer acquire 读取；所有 in-flight worker join 与 DMA/HMX drain 完成后方可复用或释放内存；严禁将 API 返回当作硬件完成。
- [ ] **跨线程防护与多 PD 准入**：强制 `owner_thread` 绑定并拒绝跨线程入侵；每个新保留变体必须独立通过真机 Multi-PD / Multi-Session 准入与零泄漏重载验证，**禁止自动继承 Base 并发结论**。

## 核心工作流与配套脚本

1. **Host 故障矩阵 + Mutation 验证**：覆盖 `-DFIXED_THREADS`、`DECODER_BLOCK_FIXED_HMX_PROJ` 与 4 层构造/清理故障矩阵 + 全部所有权 Mutation。
2. **冻结快照 TSan 验证**：运行 `tests/fixed/integration/test_fixed_tsan.sh`（含 intentional race 健康检查与源码前后哈希校验）。
3. **真机并发探针**：编译并在 QCS8550 上对目标候选运行 `.agents/skills/npu-runtime-engineer/scripts/target_concurrency_vtcm_probe.c`（校验 `iters > 0`、全部 IPC `read_exact/write_exact/waitpid`、多 PD/同 PD 准入、跨线程拒绝、4-worker bit-exact 与释放后重载）。

## Done Criteria & 按需下钻

- **Done Criteria**：① 四层状态机 + Host 6 状态全覆盖；② 故障矩阵 + Mutation + 冻结快照 TSan 全 `PASS`；③ 目标候选独立完成真机 `target_concurrency_vtcm_probe` `PASS`。
- **按需下钻**：`references/{route-dynamic.md,route-fixed.md}`、`../../knowledge/runtime-patterns/{session-lifecycle,weight-dma-pipeline,power-session}.md`、`../../knowledge/failure-cases/{cleanup-owner-loss,busy-destroy-vote,projection-publish-race}.md`。
