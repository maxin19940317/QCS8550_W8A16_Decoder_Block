# Fixed T512 Projection 无调用热循环 Blocked SoA ABBA（R5-P2-03）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
在完成 R5 第一阶段（释放 `PROJ_NO_STAGE` 残留的 2.375 MiB `project_stage` 分配、
强制 `PARALLEL_ROWS` 编译依赖、补齐 direct 路径 `FIXED_PREFILL_PROJECT_STATS` 计数）后，
针对 R5-P2-03 指出的 `fixed_prefill_requant_part` 内层调用导致 caller-saved HVX 向量
栈 spill 问题，新增显式开关 `-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA`
（依赖 `FIXED_T512 + PROJ_NO_STAGE`）：将 `project_soa_blocks_direct` 内层按 64 行
分块，热循环内仅记录 `uint64_t bad_mask`、彻底移出冷路径 `fixed_prefill_project_blocks_prepared`
函数调用，热循环后再统一修补极少数（~0.01%）坏向量。

**状态：性能候选，未晋级默认。** 控制组为完成 R5 第一阶段的 401.8 ms 栈，候选仅额外启用
`-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA`。

## 实测与归档（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **无 profile 完整调用 ABBA（pooled 10 次）**：
  - Control A：p50 = **401.802 ms**（min 397.474 / max 404.086）
  - Candidate B：p50 = **395.069 ms**（min 368.028 / max 398.902）
  - **净节省：-6.732 ms（-1.675%）**，四轮方向一致，全部 10 次 B 样本 `< 399 ms`。
- **独立 profile**（host wall p50 = 391.471 ms，各列独立 p50 不可相加）：
  - `PROJECT`：**107.281 ms**（HMX 63.325 ms + SoA 重定标 `ROPE_WORK` **44.438 ms**，上一轮 51.0 ms）
  - `PREP`（RMS）：**70.755 ms**
  - `QK_WORK`：**54.540 ms**（含复合 LUT 读回 35.757 ms）
  - `SWIGLU`：**40.516 ms**；`MIDDLE`：**38.796 ms**（含 `INPUT_ENCODE` 19.421 ms）；
    `SOFTMAX_WORK`：**24.543 ms**；`BIAS_ROPE`：**19.547 ms**；`AV_WORK`：**13.977 ms**；`COMMIT`：**13.031 ms**
- **正确性、栈与隔离**：30 次调用（180 张输出）**逐字节一致**；candidate 栈 6,296 / 3,248 B（零增长）；
  `common.test_build_contract` 42/42 通过；dynamic 默认构建 114 函数规范化反汇编一致。
- **身份与归档**：control / candidate / profile `build-identity.txt` SHA-256 分别为
  `915ee94e9e40eef20f1226e8b5aa44da3547c7985415d07c89978f64bfa6b4f4`、
  `da6f3dd8dd7027cefc339937312a7d746ad4f0063d006cc0111afa905af366a4`、
  `0529758d5167bdd3068f46012268f5737c24ae5fe683e09d3d090e21cc446fda`；
  `profile.tsv` SHA-256：`5c31ee41f2fbd6046a299a45b4da847e34877e2865099b45700ecb944dc0d308`；
  归档 `source/t512-proj-blocked-soa-abba-20261218.tar.gz`（SHA-256 `b0b5f29bc382d408929824285a4b3c613e461bc43597ba4e41b04bda72d9f5b2`），已登记 manifest。
