# 01 · SM8550 硬件心智模型与内存层级（HMX / HVX / VTCM / DMA）

> **核心思维**：在 Hexagon v73 上做优化，不是在“写快一点的 C 代码”，而是在**对齐物理硬件的带宽、页粒度、并行上下文与存储层级**。任何脱离物理边界的“纸面算术优化”都会被硬件惩罚。

---

## 1. 计算单元与并发边界
- **目标微架构**：QCS8550 / SM8550（`soc_id=603`），Hexagon v73，128-byte HVX + HMX 矩阵单元。
- **Worker 数 ≠ HVX Context 数**：当前部署使用 4 worker，但不可假设任意工作负载下 worker 数等于独占 HVX context 数；任何跨核并发必须实测验证，不靠理论线性扩展做假设。
- **关键路径法则**：HMX 与 HVX/DMA 可以并行重叠。**在已建立 Producer-Consumer 流水（如 Projection `CHUNK256`、QK `ready_heads`）的阶段，优化已被强 Producer 掩盖的 Consumer 几乎必为 0 或负收益**（实证：`PROJ_NATIVE_QF32` `+0.92 ms`、`QK_NATIVE_CLAMP` `+0.29 ms` 均 `REJECT`）。

## 2. VTCM 内存模型：页边界悬崖 > 算术容量
- **物理事实**：总容量 8 MiB，但 SM8550 驱动按 **`4 MiB` 页粒度** 分配。
- **4 MiB 页悬崖教训**：`PROJ_QKVO_VTCM` 仅因多占几百 KB 跨过 4 MiB 页边界，导致 `HAP_compute_res_query_VTCM` 剩余可用空间直接从 `4 MiB` 跌成 `0 B`（`REJECT`）。
- **规划铁律**：
  1. 绝不用逻辑 payload 字节之和估算硬件余量，必须以实测 `vtcm_avail_bytes` 与 `plan_vtcm.py` 校验为准；
  2. 所有 VTCM 向量/Gather/HMX 缓冲必须严格 **128B 对齐**，每 worker 独占 scratch + guard band，绝不共享写区。

## 3. 存储层级博弈（L1D vs VTCM vs DDR）
- **大表进 VTCM，小表留 L1D**：
  - `128 KiB` 大表（SwiGLU `65536 × 2B`）远超 L1D，放入 VTCM 走 `Q6_vgather_ARMWw` 狂省 **`6.87 ms`**；
  - `8.77 KiB` 活跃小表（Softmax 变长表）本可高效驻留 L1D，强搬进 VTCM 反而因额外开销倒退 **`+0.452 ms`**（`REJECT`）；
  - 同样不是“所有小表都不能进 VTCM”，而是必须结合访问模式与实测 `2×ABBA` 定夺。
- **128B 向量写与 Cache Line 独占**：
  - 热循环中“128B HVX 存栈 → 多次 32B 标量 `memcpy` 写 VTCM/DDR”会触发灾难性停顿（QK Query Pack 仅 25 行就吃掉 `3.92 ms`）；
  - 多核并发写 DDR/Panel 时，必须保证各 worker 的写区按 **128B Cache Line 互斥**（消灭 4-way False Sharing）。

## 4. DMA 阶梯选型与静默语义
- **按实测阶梯演进**：`COPY4` → **同步 DMA（`DMA_SYNC`）** → 异步双缓冲（`DMA_ASYNC`）。
  - `COPY4 → DMA_SYNC` 狂省 `9.41 ms`；
  - 但暴露搬运压到 `~1.68 ms` 后，异步双缓冲因描述符/等待/同步开销整体倒退（`REJECT`）。
- **Cache 与完成契约**：DMA 源地址提交前必须 `qurt_mem_cache_clean`；`Q6_dmstart_A` 返回不等于搬运完成，未确认 `Q6_R_dmwait()` 返回 `IDLE` 且描述符状态 `COMPLETE` 前，严禁复用、释放或销毁资源 Owner。
