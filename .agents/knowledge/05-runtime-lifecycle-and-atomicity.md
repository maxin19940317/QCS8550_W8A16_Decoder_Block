# 05 · Runtime 事务所有权、并发安全与失败原子性

> **核心思维**：DSP 端资源（HMX 锁、电源投票、VTCM、DMA 通道、QuRT 线程栈）一旦泄露或悬挂，轻则静默数据损坏，重则整颗 DSP 子系统宕机。**生命周期安全永远高于一切微优化。**

---

## 1. 四层事务化资源所有权（`HMX → Prefill → Projector → Block`）
- **三态机**：每个资源 Owner 严格维护 `BUILDING / READY / CLEANUP_PENDING`。
- **获取与回滚对称**：
  - 任何资源（锁/DMA/电源/VTCM）获取成功后立即记位，**仅在 API 明确返回释放成功后才清位**；
  - 构造失败回滚（例如 HMX lock 成功但后续 setup 失败、且 rollback unlock 也失败）与正常析构失败**同等处理**：严禁忽略 destroy 返回值，必须转入 `CLEANUP_PENDING` 并保留 Owner 供 `release()` 重试；
  - 严禁销毁尚未确认静默的 DMA 或电源投票 Owner，严禁在 `BUSY` 状态下擅自降频或撤销电源投票。

## 2. 线程生命周期、发布同步与严格类型安全
- **QuRT 线程退出语义**：Worker 栈与信号量只能在 `qurt_thread_join` 返回成功（或确认已退出允许状态）后释放。
- **跨线程发布**：Producer-Consumer 队列（`ready_chunks`、`ready_heads`、`producer_done`）必须使用 `__ATOMIC_RELEASE` / `__ATOMIC_ACQUIRE` 成对同步，发布前数据必须已完全写入可见内存。
- **零别名违例**：经由 `void *` 跨函数传递的 worker 上下文结构体（如 `struct fixed_commit_work`），发送端与接收端必须共享**同一个文件级/头文件结构体定义**，杜绝“同布局不同结构体”触发 strict aliasing UB。

## 3. 失败原子性与 Host 故障恢复状态机
- **失败绝不脏写**：所有可能失败的检查（如 4-worker 并行 `INPUT_CHECK`）与准入（如 `COMMIT` 的 `dispatch` 准入）必须在修改任何可见输出缓冲、`b->keys/b->values` 或推进 `b->length` 之前完成。
- **Host 三类故障严格分离**：
  - `REJECTED`（白名单业务拒绝，如非法参数/非有限输入）：KV 与状态未变，引擎健康，可安全重试；
  - `ENGINE_FAULT`（DMA 未静默、HMX/资源清理失败、`CLEANUP_PENDING`）：禁止继续计算，必须走重建/释放重试；
  - `UNKNOWN`（RPC 传输中断/超时，无法确认 DSP 是否已提交）：**严禁盲目按旧位置重试**，必须显式恢复或重建会话。
- **单测防盲区**：`FAKE_PIPELINE` 等测试变体不得绕过非有限输入检测，必须在四分区首尾注入 `NaN/±Inf` 验证返回 `DECODER_BLOCK_NONFINITE` 且输出哨兵零污染。
