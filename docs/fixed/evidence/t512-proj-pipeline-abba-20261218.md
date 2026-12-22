# Fixed T512 Projection 异步 HMX Producer + 3-Worker HVX Consumer 流水线 ABBA

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
在 344.4 ms 栈中，`PROJECT`（108.7 ms）仍严格串行执行主线程 HMX（63.4 ms）与
4-worker HVX 重定标（45.3 ms）。新增显式开关 `-DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE`
（依赖 `FIXED_T512 + PROJ_BLOCKED_SOA`）：
1. 在 `fixed_project.c` 新增直接符号分发的异步后台原语 `fixed_pool_bg_begin` /
   `fixed_pool_bg_join`，复用现有 3 个常驻后台 worker（零新建线程、无间接调用 `callr`）；
2. 在 `fixed_prefill_hmx.c` 新增 `fixed_prefill_hmx_project_blocks_stream()`，主线程
   专职 HMX Producer，每完成 256 输出列（8 tiles）落入 `h->sum` 专属列区间后以
   `__ATOMIC_RELEASE` 发布，立刻启动下一 chunk 的 HMX 计算；
3. 3 个后台 worker 并发消费互不重叠的行段 × 已发布列区间（`project_soa_blocks_direct_range`），
   投影结束（含错误路径）先发布 `producer_done` 并 join 全部 worker 后返回，外层 `COMMIT`
   保持 100% 失败原子性。

**状态：性能候选，未晋级默认。**

## 实测与归档（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **无 profile 完整调用 ABBA（pooled 10 次）**：
  - Control A：p50 = **343.869 ms**（min 335.645 / max 348.980）
  - Candidate B：p50 = **310.126 ms**（min 306.972 / max 313.464）
  - **净节省：-33.743 ms（-9.813%）**，全部 10 次 B 样本与 A 样本无重叠（间隙 22.2 ms）；
    相对 R5 冻结基线（399.3 ms）累计 **-89.2 ms（-22.3%）**；相对 R2 历史基线（1645.9 ms）
    累计 **-1335.7 ms（-81.16%，整体提速 5.31×）**。
- **独立 profile**（host wall p50 = 310.918 ms，各列独立 p50 不可相加）：
  - `PROJECT`：108.708 → **73.410 ms**（`QKV_BIAS_WORK` HMX 71.126 ms，尾等待 `ROPE_WORK` 45.3 → **2.071 ms**，95.4% 重定标重叠进 HMX）
  - `QK_WORK`：**52.862 ms**（含复合 LUT 读回 36.640 ms）
  - `PREP`（RMS）：**40.639 ms**；`SWIGLU`：**40.291 ms**；`SOFTMAX_WORK`：**24.414 ms**；
    `MIDDLE`：**23.165 ms**（含 `INPUT_ENCODE` 3.310 ms）；`BIAS_ROPE`：**19.390 ms**；
    `AV_WORK`：**13.962 ms**；`COMMIT`：**12.287 ms**
- **正确性、栈与隔离**：30 次调用（180 张输出）**逐字节一致**；candidate 栈 **6,320 / 8,192 B**，
  worker **3,248 / 4,096 B**；`common.test_build_contract` 42/42 通过；dynamic 默认构建
  114 函数规范化反汇编一致。
- **身份与归档**：control / candidate / profile `build-identity.txt` SHA-256 分别为
  `4df71bd63b549e19a5c100c4ef31507ee5164e7f578bff7b6cc278e384f0f28b`、
  `3b2fd3e6247a6dd4be437353aa230c7e3272aa6fb443f1885451525134d2286e`、
  `62ccff8bef87f1c900abfe73096edea961b0d56f3ea5e95cc5065ee2cc2f6be7`；
  `profile.tsv` SHA-256：`c4ed74ae19c1b58bbaff5e4e629d1296c67ba02d709ed97debfa4d1527a3ebf8`；
  归档 `source/t512-proj-pipeline-abba-20261218.tar.gz`（SHA-256 `3941afa472b4dced99d71c1a9d141e90f1eb19d6142226f6d357eafb912e0cfa`），已登记 manifest。
