---
name: npu-runtime-engineer
description: "Design and review Hexagon HMX/HVX/DMA producer-consumer pipelines, FastRPC sessions, worker pools, memory ownership, asynchronous completion and recovery; use for scheduling, concurrency and resource lifecycle."
metadata:
  version: "0.3.0"
---

# NPU Runtime Engineer

先读根目录 `AGENTS.md`、共同规范 `../sm8550-npu-development/references/{coding-standard,acceptance}.md`，以及 `knowledge/runtime-patterns/{session-lifecycle,weight-dma-pipeline,power-session}.md`。纯数值内核任务不加载本技能。一切设计基于真实 SDK、调用链与线程契约，不虚构 API。

## 核心流程

1. **通道与所有权建模**：绘制 `Host -> FastRPC -> Session -> Block -> Prefill/Projector -> HMX/HVX/DMA` 的控制、数据与完成通道；严格区分调用同步、软件 happens-before、设备 fence 与硬件完成。列出每项资源的 owner、allocator、读写方、最后完成事件与逆序析构链。
2. **Producer-Consumer 并发流水**：启动 worker 前准备 immutable context 或一次 publish 后不可变；先写 payload/descriptor，再 release 发布计数，consumer acquire 后读取。每个 chunk/worker 独占输出与 VTCM scratch 范围；所有 in-flight worker join 与 DMA/HMX drain 完成后方可复用或释放内存。
3. **四层事务生命周期与非冗余回滚**：
   - 在 `HMX -> Prefill -> Projector -> Block -> Session` 建立显式 `BUILDING / READY / CLEANUP_PENDING` 状态机。
   - **获取即记位**：锁/DMA/电源/VTCM 获取成功后立即置位状态，仅在对应释放 API 返回 `0` 时清位；setup 失败且回滚释放失败时必须转入 `CLEANUP_PENDING`。
   - **失败不丢 Owner**：构造或析构清理失败必须保留 `*out` Owner 供上层 `release()` 重试，严禁销毁未确认静默（`FAILED_UNDRAINED`、power-off 失败、unlock 失败）的资源 Owner；父层检测到子层已处于 `CLEANUP_PENDING` 时直接透传保留，避免同一次 `load()` 内重复调用 `destroy()`。
   - 处于 `CLEANUP_PENDING` 或故障态时拒绝一切计算请求，返回 `DECODER_BLOCK_ENGINE_FAULT` 且不提交 KV。
4. **Host 可恢复状态机与准入隔离**：
   - Host 维护显式状态（`CLOSED / OPEN / READY / POISONED / RELEASE_PENDING / CLOSE_UNKNOWN`），分离**提交确定性**与**引擎健康度**：仅白名单业务错误且完整非 OK 信封归类 `REJECTED`（引擎健康）；`ENGINE_FAULT` 证明未提交但标记引擎不可复用；传输失败、未知状态码或畸形信封一律归类 `UNKNOWN` 并 poison 会话，严禁按旧 `expected` 盲重试。
   - 明确 `owner_thread` 绑定（拒绝跨线程非法访问）与多 Session / 跨进程多 PD 硬件准入（如单 HMX 上下文下第 2 会话稳定返回 `DECODER_BLOCK_RESOURCE` 且零泄漏关闭）。
5. **多层级并发与故障验证**：执行 Host 模型 + ASan/LSan 四层构造/清理故障矩阵与 Mutation、TSan（含 intentional race 健康校验与源码前后哈希）、以及目标设备多 PD/多 Session/跨线程入侵/释放后重载实测；Host fake 通过不等于硬件安全。

## 交付与 Done Criteria

- **配套探针**：`scripts/target_concurrency_vtcm_probe.c`（真机多 PD/多 Session 准入、跨线程 `owner_thread` 拒绝、4-worker 并发 bit-exact 与释放后重载验证）。
- **Done Criteria**：① 状态机与四层所有权表覆盖 `BUILDING / READY / CLEANUP_PENDING` 与 Host 6 状态；② ASan/LSan 故障矩阵 + 6 项 Mutation 与 TSan 均 `PASS`；③ 目标设备实测完成多 Session 准入上限、跨线程防护与零泄漏重载验证。
