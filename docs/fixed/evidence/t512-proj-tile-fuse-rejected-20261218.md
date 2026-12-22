# Fixed T512 Projection 单线程 Tile-level Epilogue Fusion 淘汰记录（R4-P2-05）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
假设：将 `project_soa_blocks` 的 Q40 HVX 重定标直接融合进 `fixed_prefill_hmx_project_tile_soa`
的 HMX VTCM 读回循环（显式开关 `-DDECODER_BLOCK_FIXED_T512_PROJ_TILE_FUSE`），可消除
24.75 MiB INT32 partial 写读与 24.75 MiB `project_stage` 拷贝，从而降低 `PROJECT`（128.8 ms）
与整块 wall。

**状态：拒绝（数值通过，但未通过完整调用性能门，不并入最优栈）。**

## 实测与归因（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **正确性与栈**：ABBA 四轮 + 独立 profile 共 30 次调用（180 张最终 hidden/K/V 输出）
  与独立 CPU 参考**逐字节一致**；栈预算 6,304 / 3,248 B。
- **无 profile 完整调用 ABBA（pooled 10 次）**：
  - Control A（4-worker 并行 SoA 重定标）：p50 = **410.889 ms**（min 403.783 / max 418.716）
  - Candidate B（单线程 Tile-level Fusion）：p50 = **417.738 ms**（min 414.944 / max 418.658）
  - **变化：+6.849 ms（+1.667%，回退）**，四轮方向一致（A1 410.5 → B1 418.2 → B2 416.1 → A2 411.2）。
- **独立 profile**：`PROJECT` = 128.367 ms（Control 约 128.8 ms），host wall p50 = 416.020 ms。
- **根因**：单线程在 VTCM 读回后串行执行 Q40 重定标虽消除了中间缓冲流量，但失去了
  4-worker 并行度，且按 32-列 tile 跨行大步长（如 FFN `4864 × 2 = 9,728 B`）非连续
  写回 `codes` 造成 cache-line 写惩罚，二者抵消后反慢 6.8 ms。

## 架构结论与归档

- **不可重复做法**：不再尝试纯单线程串行的 Projection Tile Fusion。
- **有效方向**：1）保留 4-worker 并行，仅在内部私有缓冲路径去除 `project_stage` 24.75 MiB
  冗余拷贝；2）或采用 HMX 主线程与 HVX 后台 worker 异步双缓冲流水线。
- 归档：`source/t512-proj-tile-fuse-rejected-20261218.tar.gz`，SHA-256
  `fd643f7a9aa5106b51ab849991b8ab4375402ab6a80e34c1ce937a28bedc0eb4`，已登记 manifest。
