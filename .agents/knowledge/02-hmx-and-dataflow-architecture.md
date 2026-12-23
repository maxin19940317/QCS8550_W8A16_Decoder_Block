# 02 · HMX 矩阵计算与数据流架构

> **核心思维**：高性能 NPU 推理的本质是**最小化数据搬运次数**与**最大化 HMX / HVX / DMA 三单元重叠**：权重搬运一次算多组激活、激活打包一次供多路投影复用、中间累加不落盘全量 INT64、输出直接 tile 级重量化。

---

## 1. W8A16 分平面 `Blocks32` 累加（拒绝全量 `INT64`）
- **原理**：U16 激活拆为低/高两个 U8 平面分别送入 HMX `u8×i8 → int32` 累加器，Readback 后在 HVX 上直接合并 `hi + (lo >> 8)` 为 32-bit `blocks`。
- **位宽铁律**：必须给出最坏位宽数学证明（如 `K=4864` 合并上界 `159,381,120 << INT32_MAX`），严禁静默破坏 legacy raw sum API 语义。

## 2. 激活复用、4-Worker 并行打包与全寄存器驻留
- **同源激活复用**：`Q/K/V` 共用 `RMS1` 输出、`Gate/Up` 共用 `RMS2` 输出，通过指针+维度命中复用 VTCM 内已打包激活，绝不重复打包。
- **4-Worker 并行打包（`ACTPAR`）**：按 4-row 对齐切片并行写入互不重叠的 VTCM 区域，全部 worker 返回 `0` 且 join 后才启动 HMX。
- **零 HVX Spill 驻留**：`load_activation_rows` 通过精简常驻向量寄存器将栈帧从 `1408 B` 压到 `32 B`、循环内 HVX spill 从 `7 → 0`，净省 `0.48 ms`（100% bit-exact）。

## 3. Producer-Consumer 流水与分块粒度选择
- **黄金配置**：`FFN_GROUP = 4`、`PROJ_CHUNK_COLS = 256`、`NO_STAGE` + `BLOCKED_SOA` + `DMA_SYNC`。
  - 主线程作 Producer 驱动 HMX + `DMA_SYNC`，每产出 256 列通过 `__ATOMIC_RELEASE` 发布给 3 个 HVX Worker 并行重量化；
  - 权重加载一次复用 4 个 64-row tile，消除多余 DDR 往返。
- **已证伪的反方向（不再重复）**：
  - `FFN_GROUP = 8`、`CHUNK_COLS = 512`、`COPY8`、`FULL_L2FETCH`（缓存/VTCM 压力倒退）；
  - 单线程 Tile Fusion（为省中间写而牺牲多 worker 并行度，整体大幅倒退）。

## 4. 4-Row 128B HVX 向量化打包范式（QK & Softmax）
- **通用公式**：面对 `32B/row` 的 HMX/Panel 布局，严禁单行写栈缓冲再 `memcpy(32)`。一次加载 4 行，按与 `store_rows4` 同构的 `Q6_Vb_vpacke/vpacko(v, v)` + `Q6_W_vshuff_VVR(..., 32 / 64)` 拼出完整 128B 向量直接写入目标地址：
  - **QK Query Pack**：单处 25 行替换直砍 **`-3.432 ms`**（100% bit-exact）；
  - **Softmax + AV Panel Pack**：配合 4-row 组分配消除 4-way False Sharing，再砍 **`-1.377 ms`**（100% bit-exact）。
