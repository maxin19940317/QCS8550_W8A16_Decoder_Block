# Fixed T512 Projection 4-Worker 去 Stage 直写与 `col`-Outer SoA 复用 ABBA（突破 400 ms）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
在淘汰单线程 `PROJ_TILE_FUSE`（+6.85 ms）后，保留 4-worker 并行度，新增显式开关
`-DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE`（依赖 `FIXED_T512 + PROJ_BLOCKS32 + PROJ_HVX`，
与 `PROJ_TILE_FUSE` 互斥）：
1. 在 `fixed_prefill_soa.h` 新增内部私有缓冲直写入口 `project_soa_blocks_direct()`，
   保留原公开事务性 `project_soa_blocks()` 不变，消除 `project_stage` 的 24.75 MiB 读写拷贝
   （最终公开输出仍由外层 `COMMIT` 原子保护）；
2. 将循环重排为 `col`-outer / `row`-inner，每 32 个输出通道的 5 个 SoA 常量向量仅 load 一次
   并在寄存器中复用全部 `rows` 行，消除 95 KiB SoA 参数反复冲刷 L1D。

**状态：性能候选，未晋级默认。** 控制组为 415.7 ms 栈，候选仅额外启用
`-DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE`。

## 实测与归档（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **无 profile 完整调用 ABBA（pooled 10 次）**：
  - Control A：p50 = **415.744 ms**（min 406.258 / max 418.955）
  - Candidate B：p50 = **399.302 ms**（min 395.685 / max 403.581）
  - **净节省：-16.442 ms（-3.955%）**，全部 10 次 B 样本严格快于 A；完整 T512 prefill
    首次跌破 **400 ms**（相对 R4 冻结基线 593.0 ms 累计 **-193.7 ms / -32.67%**；
    相对 R2 历史基线 1645.9 ms 累计 **-1246.6 ms / -75.74%，整体提速 4.12×**）。
- **独立 profile**（host wall p50 = 398.137 ms，各列独立 p50 不可相加）：
  - `PROJECT`：**114.802 ms**（HMX 63.635 ms + SoA 重定标 `ROPE_WORK` **51.025 ms**）
  - `PREP`（RMS）：**70.651 ms**
  - `QK_WORK`：**54.530 ms**（含复合 LUT 读回 35.737 ms）
  - `SWIGLU`：**40.057 ms**
  - `MIDDLE`：**39.487 ms**（含 `INPUT_ENCODE` 19.397 ms、`RESIDUAL1/2` 8.302 / 8.682 ms）
  - `SOFTMAX_WORK`：**24.763 ms**；`BIAS_ROPE`：**19.650 ms**；`AV_WORK`：**13.986 ms**；`COMMIT`：**12.920 ms**
- **正确性、栈与隔离**：30 次调用（180 张输出）**逐字节一致**；candidate 栈 6,304 / 3,248 B；
  `common.test_build_contract` 42/42 通过；dynamic 默认构建 114 函数规范化反汇编一致。
- **身份与归档**：control / candidate / profile `build-identity.txt` SHA-256 分别为
  `37589511fb525ea352238b1f81c7a3669c034ef6bf96aaef4feea34b93485db1`、
  `faeead687578fb0af515758554684287762c550ebbe7e34f77d3e96bbe39c207`、
  `d98be877a8deb60562535c5c158fd950040f00f850a69fe643368ad67dd3d324`；
  `profile.tsv` SHA-256：`33ee7a752b5caaf6ba66b3459c4ea4cdd434c72c1768238e120d36ccc66574f3`；
  归档 `source/t512-proj-nostage-colouter-abba-20261218.tar.gz`（SHA-256 `905022fe90223045a599e5fc701ce905c4056b72f8d4080ce1c56c9aa9135459`），已登记 manifest。
