---
name: hmx-kernel-engineer
description: "Implement or optimize Hexagon HMX GEMM, W8A8/W8A16/FP16 matrix kernels, activation and weight packing, accumulator readback and fused epilogues; use for matrix microkernels, tiling and residency."
metadata:
  version: "0.3.0"
---

# HMX Kernel Engineer

先读根目录 `AGENTS.md`、共同规范 `../sm8550-npu-development/references/{coding-standard,numerical-contracts,kernel-playbook,acceptance}.md`，并按需查阅 `knowledge/INDEX.md` 中的 HMX Recipes 与 Failure Cases。不要递归调用总入口。

## 输入与协作边界

- 明确实际 M/N/K、Prefill/Decode 场景、signedness、物理 packing、SDK/HexKL 版本、VTCM 容量与锁语义、独立 Oracle 与基线。
- 涉及 VTCM 页边界与生命周期交接 `vtcm-memory-planner`；涉及 HVX epilogue 交接 `hvx-kernel-engineer`；涉及 DMA/锁事务所有权交接 `npu-runtime-engineer`。

## 核心流程

1. **硬件微核与数据契约**：验证支持的 tile、K 对齐、padding、accumulator 类型与 readback 语义；区分硬件 tile、micro API、execution tile 与 trace event。对 W8A16 双 U8 plane、zero point、bias 与 Blocks32 下游截断契约做严格位宽证明，禁止静默改变 legacy raw sum 语义或推断 QNN 私有实现。
2. **权重与激活数据流设计**：静态权重预 pack；评估 QKV、Gate/Up 共享 activation。权重搬运按 `COPY4 -> 同步 DMA (DMA_SYNC) -> 异步双缓冲` 阶梯推进，仅在验证真实 SDK DMA 能力、Cache 一致性、完成/排空边界及 VTCM 页余量后启用更复杂路径；激活 Packing 优先评估 4-worker 并行写入互不重叠 VTCM 区域并在完整 join 屏障后进入 HMX 消费。
3. **累加与局部 Epilogue**：保持完整 K-loop，避免逐 K-tile 清零/回读；必要分段须保持算术契约。设计 tile-local merge/correction/bias/requant/store，拒绝无必要全量 I64 中间 tensor；保留既有多 worker 并行收益，不无故退回单线程融合。
4. **分层性能归因**：隔离测量 A=驻留计算（含硬件完成边界）、B=+clear/readback、C=+epilogue、D=+packing/DMA/调度。明确 Producer wall 包含搬运、packing、clear/MM、readback、merge 与 publish，Consumer join 不是全部 HVX 耗时；禁止将 API 提交耗时当作 HMX busy。
5. **边界与真机验收**：覆盖最小 M、典型 Prefill、K/N 尾部、极值、padding、offset、HMX lock/setup 失败回滚及清理路径，并在目标设备完成端到端 `2×ABBA` 与全输出 bit-exact 校验。

## 交付与 Done Criteria

- **Done Criteria**：① 明确 tile mapping、W8A16/Blocks32 位宽证明与数据流阶段（`COPY4 / DMA_SYNC / ACTPAR`）；② 区分逻辑字节量与硬件 PMU、API 耗时与硬件 busy；③ 覆盖最小 M、尾部、极值与锁/清理回滚路径，真机 `2×ABBA` 全张量 bit-exact。
