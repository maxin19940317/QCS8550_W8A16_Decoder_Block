# Kernel 开发与硬件调度手册（V0.3.1）

## 如何选择优化

先查实测热点与历史 `evidence/experiment-ledger.jsonl`（严禁重复已 `REJECT` 方案，除非建立新可测假设）。若 Requantization/RoPE/RMS/SwiGLU/Commit 占主导，优先解决标量后处理与数据局部性；若驻留 GEMM 已慢，先隔离 Microkernel。每次只做单因子改动，实测验证后再重新 Profile；**绝不将两项独立单因子收益直接相加**，叠加组合须单独 `2×ABBA` 实测。

## HVX Epilogue 与 VTCM Gather LUT

1. 用已验证的 HMX raw accumulator 及独立 scalar Oracle 定义接口；验证输入 lane 顺序、signedness 和对齐。
2. Prepare 阶段将 correction/multiplier/shift/bounds 转为向量友好 SoA；针对固定参数做最坏位宽与动态误差守卫证明。
3. Load low/high → Merge blocks → Correction → Wide multiply → Rounding predicate → Shift/Saturate/Pack → Store。避免整矩阵 `I64` 或逐 lane 参数提取。
4. **VTCM Gather LUT 选型**：对 64–128 KiB 级静态/准静态表（如 SwiGLU 128 KiB 表、QK 64 KiB 表）且命中率极高的路径，可将表驻留 VTCM 并用 `Q6_vgather_ARMWw` + `Q6_Vh_vdeal_Vh` 向量化查表，每 worker 独占 128B VTCM scratch；对小于 L1D 且低复用/变长的小表（如 Softmax exp 表），须先测真实表长，严禁无条件迁移至 VTCM。
5. 仅边界或不支持 Lane 走精确 fallback；对 fallback 稀疏/密集均测试；高命中率不是假设，必须测量。
6. 对照 V73 PRM 与实际 SDK 头文件验证 Intrinsic 真实签名（如 `Q6_Vb_vpacke_VhVh`），并在 `hexagon-sim --mv73`（映射真实 VTCM 页 + `SIM_ACQUIRE_HVX` + `SIM_SET_HVX_DOUBLE_MODE`）执行 lane-level 与全索引差分/Mutation 测试。

## HMX 与并行数据流

分清 Hardware/Microkernel/Execution/Graph Tile。记录实际 HMX API 能力与 accumulator ownership。当前工程案例 `A[64,32] U8`、`W[32,32] I8`、`C[64,32] I32` 是 micro API 逻辑形状，不代表全部硬件模式。

- **权重搬运阶梯**：静态权重预 Packing → `COPY4` → 同步 User DMA（`DMA_SYNC`，配合 `qurt_mem_cache_clean`）→ 仅当暴露搬运等待足够大且经真机 `2×ABBA` 证明净收益时才考虑异步双缓冲（当前 QCS8550 T512 下 `DMA_SYNC` 暴露耗时仅 `~1.68 ms`，异步双缓冲已证伪 `REJECT`）。
- **激活打包与提交并行化**：QKV / Gate-Up 共享预打包激活；4-worker 并行写入互不重叠的 VTCM 激活区（`ACTPAR`）或并行窄化+融合 `k_sums`+并行拷贝输出（`COMMIT_OPT`），必须等待完整 join 屏障完成后才启动 HMX 消费或原子推进 KV length。
- **并发与融合权衡**：保持完整 K-loop，避免逐 K-tile 清零/回读；Projection 采用 `CHUNK256` release/acquire 生产者-消费者流水重叠 HMX 与 3-worker HVX，严禁为了 tile-local 融合退回单线程而牺牲多 worker 吞吐。
- **四组隔离归因**：A 驻留 A/W 的计算（覆盖真实硬件完成边界）；B 加 Clear/Readback；C 加 Epilogue；D 加完整 Packing/Load/调度。保持工作量与输出正确性一致，防止仅计 submit 或无效计算。

## Memory / VTCM 页边界 / Scheduler

- 建立 buffer descriptor：`size / alignment / offset / first use / last completion`；跨线程及异步设备访问须显式完成事件。
- **VTCM 页边界感知**：必须结合 `HAP_compute_res_query_VTCM` 实测硬件页粒度与剩余容量（SM8550 按 4 MiB 页分配）；严禁为了省少量 DDR 读取而跨越 4 MiB 页边界耗尽剩余 VTCM（参见 `proj-qkvo-vtcm-page-cliff.md`）。
- Worker pool 常驻；区分 software worker count 与真实 HVX context；HMX accumulator 单一所有权；所有正常与错误路径遵循四层 `BUILDING / READY / CLEANUP_PENDING` 事务生命周期。

## 技术依据（按需查阅，不代替当前 SDK）

- Qualcomm Hexagon V73 HVX Programmer's Reference Manual: https://docs.qualcomm.com/doc/80-N2040-54/80-N2040-54.pdf
- 当前安装的 Hexagon SDK / HexKL / QuRT / FastRPC / HAP resource API headers、文档和库。
- 项目内部 QNN OP_TRACE、Tensor Dump、真实设备 `2×ABBA` 与持续热稳态证据。第三方实现仅供参考，不代表目标硬件能力的证明。
