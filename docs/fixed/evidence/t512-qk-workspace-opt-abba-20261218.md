# Fixed T512 QK Workspace 预分配、融合直写与读回优化 ABBA（R4-P2-04 + R4-P2-01b）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
在开启 `-DDECODER_BLOCK_FIXED_T512_KV_PANELS`（505.7 → 486.1 ms，归档 `6d1d4f60...`）后，
`QK_WORK` 仍占 124.9 ms（第一大热点），主要源于每 tile 的 896 KiB stage 动态分配 / 7 MiB
清零 / 3.5 MiB 拷贝、`qk_matrix`/`qk_packed`/`qk_qrows` 反复动态分配、逐字节标量
`load_attention` 及 `qk_readback_lut` 内层逐 lane 边界分支。

新增显式开关 `-DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT`（依赖 `FIXED_T512 + QK_SCORE_FUSE`）：
1. 在 `struct fixed_prefill_hmx` 创建时预分配 `qk_matrix`、`qk_packed`、`qk_qrows` 并在销毁时逆序释放；
2. 融合非 dump、非变异路径下 `hmx_qk_impl` 直写内部私有 `p->score`（最终提交仍由外层 `COMMIT` 原子保护），消除 896 KiB `malloc` / 7 MiB `memset` / 3.5 MiB `memcpy` / `free`；
3. `load_attention` 在 `width % 64 == 0` 时改用 HVX `vpacke`/`vpacko` 拆分高低字节；
4. `qk_readback_lut` 先用 HVX 向量一次判定整行 32 lanes 全命中 LUT，全命中时走无分支 4 路展开。

**状态：性能候选，未晋级默认。** 控制组为 `+KV_PANELS` 栈（484.8 ms），候选仅额外启用
`-DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT`。

## 实测与归档（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **无 profile 完整调用 ABBA（pooled 10 次）**：
  - Control A：p50 = **484.787 ms**（min 476.993 / max 490.668）
  - Candidate B：p50 = **416.570 ms**（min 410.920 / max 418.394）
  - **单轮净节省：-68.217 ms（-14.072%）**；相对 R4 冻结基线（593.0 ms）累计 **-176.4 ms（-29.75%）**；相对 R2 历史基线（1645.9 ms）累计 **-1229.3 ms（-74.69%，3.95×）**。
- **独立 profile**（host wall p50 = 411.821 ms，各列独立 p50 不可相加）：
  - `QK_WORK`：124.913 → **54.579 ms**（含 `ROPE_COS_MUL_WORK` 56.267 → **35.794 ms**）
  - 当前全图主要热点：`PROJECT` **128.841 ms**（HMX 62.7 ms + SoA 重定标 65.9 ms）、`PREP`（RMS）**70.568 ms**、`QK_WORK` **54.579 ms**、`SWIGLU` **40.327 ms**、`MIDDLE` **39.147 ms**、`SOFTMAX_WORK` **24.751 ms**、`BIAS_ROPE` **19.691 ms**、`AV_WORK` **13.955 ms**、`COMMIT` **11.430 ms**。
- **正确性、栈与隔离**：30 次调用（180 张输出）**逐字节一致**；candidate 栈 6,304 / 3,248 B；`common.test_build_contract` 42/42 通过；`test_fixed_memory_trace.sh` PASS；dynamic 默认构建 114 函数规范化反汇编一致。
- **身份与归档**：control / candidate / profile `build-identity.txt` SHA-256 分别为
  `419213ecee95e1978c369d3f3fdcb4d907121f05ec192d6f0e08f3465a92a2ee`、
  `7044e57a6381926bbe5f5d97cadc298c7351a1fdb3745b2ee3a0315d341f9452`、
  `a34f1450dd75c34e23c2c9a965a7f8747ae93c441a6d3313e902f37687b68716`；
  `profile.tsv` SHA-256：`06e0a831cc266f78a8ec570d6ff2fe175e4c828183e4bd31eb87be5fa7ae2a24`；
  归档 `source/t512-qk-workspace-opt-abba-20261218.tar.gz`（SHA-256 `0ec86e9f39d09b44d85ccb68cf0a2e72e40ba366819ca0786e277bd257c004f2`），已登记 manifest。
