# Fixed T512 SwiGLU HVX Q32 向量化 ABBA（R4-P2-02）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
原 `fixed_prefill_swiglu_hvx()` 仅向量化访存，主体仍逐 lane 执行标量 `swiglu_code()`
（`SWIGLU = 93.312 ms`）。新增显式开关 `-DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX`
（依赖 `FIXED_T512 + SWIGLU_INTEGER`）：保留 65536-entry 精确 SiLU LUT，复用低栈
32-lane Q32 HVX 乘法与护栏（仅不安全 lane 回退精确 `node_code`），以
`Q6_Vuh_vpack_VwVw_sat` 一次性 128B 写回。

**状态：性能候选，未晋级默认。** 控制组为上一轮 `INPUT_ENCODE_HVX` 栈（551.5 ms），
候选仅额外启用 `-DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX`。

## 实测与归档（QCS8550 / kalama，transport 1，未锁频 ADVISORY）

- **无 profile 完整调用 ABBA（pooled 10 次）**：
  - Control A：p50 = **551.548 ms**（min 541.787 / max 557.481）
  - Candidate B：p50 = **499.195 ms**（min 484.837 / max 506.485）
  - **净节省：-52.353 ms（-9.492%）**，完整 T512 prefill 首次跌破 500 ms。
- **独立 profile**（host wall p50 = 510.769 ms，各列独立 p50 不可相加）：
  - `SWIGLU`：93.312 → **41.415 ms**（2.25×）
  - 残余主要热点：`QK_WORK` **145.896 ms**、`PROJECT` **130.377 ms**、`PREP`（RMS）**70.212 ms**、`SWIGLU` **41.415 ms**、`MIDDLE` **39.157 ms**（含 `INPUT_ENCODE` 19.323 ms）、`SOFTMAX_WORK` **25.438 ms**、`BIAS_ROPE` **19.708 ms**、`AV_WORK` **17.679 ms**。
- **正确性、栈与隔离**：30 次调用（180 张输出）与独立 CPU 参考**逐字节一致**；栈预算 6,024 / 3,248 B；`common.test_build_contract` 42/42 通过；dynamic 默认构建 114 函数规范化反汇编一致。
- **身份与归档**：control / candidate / profile `build-identity.txt` SHA-256 分别为
  `e1fb874d0dda44d7aa7c132bfdec100caed1a1d9774e7478a074ab84a4de4cf8`、
  `f9a9b6b61f9212381c873abff61e4d760c9333755d2c37f3b05a01a9ad6dd32e`、
  `a9cfa55ce5e95d86874e5056e185882071904aeff1398d3c34fee2b694b03136`；
  归档 `source/t512-swiglu-hvx-abba-20261218.tar.gz`（SHA-256 `cd124faa2bb3513093a1f579141c3a524ce783c8d4de0696daa06719968f86f7`），已登记 manifest。
