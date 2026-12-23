# HMX 激活并行打包（`PROJ_ACT_PARALLEL`）

- **归属域**：HMX / HVX / Runtime
- **状态**：`RETAIN`（R11 于 QCS8550/kalama、Hexagon v73 验证通过）
- **编译宏**：`-DDECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL`（依赖 `PROJ_PIPELINE` + `PARALLEL_ROWS`）
- **来源**：`docs/fixed/review/（仓库归档）`、`docs/fixed/review/（仓库归档）`、`docs/fixed/review/（仓库归档）`

## 适用场景

将 T512 Projection 阶段 `512 × K` INT16 激活向 HMX tile 布局的打包任务并行化，缩短激活准备路径耗时。

## 核心实现与不变式

- 将 `512 × K` INT16 激活的 HMX tile 打包切分给全部 4 个 Hexagon worker 线程（`worker_idx = 0..3`），在 HMX projection 消费前各自写入互不重叠的 VTCM 激活区域。
- **发布与可见性**：各 worker 仅写入严格不相交的目标切片；必须等待完整信号量 join 屏障完成后，Thread 0 才可启动 HMX `mm` 消费。

## 数值与内存契约

- 在所有 worker 完成 join 前，严禁发布可变 worker 上下文指针或释放/复用 VTCM 区域。
- 打包结果须与串行打包逐字节一致，不改变下游 HMX 矩阵乘与重量化数值契约。

## 实测收益与限制

- MAX/MASK + `DMA_SYNC` 配置下，T512 P50 耗时 `71.461224 -> 68.974505 ms`（`-2.487 ms`）。
- 强依赖 `PROJ_PIPELINE` 与 `PARALLEL_ROWS`，不可脱离前置流水线与线程模型单独开启。

## 验证要求

- 无操作（no-op）Host 桩代码不足以证明 HVX 打包正确性。
- 必须通过真实 Hexagon v73 反汇编/执行、TSan Host 并发复放，以及 QCS8550 真机多 worker 校验（`target_concurrency_vtcm_probe` + 相对 CPU Oracle `288/288` EXACT）。
