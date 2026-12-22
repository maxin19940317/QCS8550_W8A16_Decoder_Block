# Fixed T512 AV Epilogue 可信行 HVX 精确重定标 ABBA（R3-P2-02）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
假设：`av_lut_row` 对 458,752 个输出元素逐个执行标量 INT64 溢出检查及
`fixed_prefill_av_lut_code` 查表函数调用（独立 profile 中 `AV_REQUANT_WORK = 96.736 ms`）。
新增显式开关 `-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX`（依赖
`FIXED_T512 + AV_PREFIX + AV_BLOCK_LUT + AV_ZP0`）：在 `pe.offset == 0`、
`ve.offset ∈ [-255, 0]`、`probability_sum <= 65536` 且向量级无 INT32 溢出检验
通过时，直接用与 `project_soa_blocks` 同款的 HVX Q40 精确整数重定标 + 护栏一次
产出 32 个 `uint16_t` 码写回 `stage`（仅不安全 lane 回退精确 `attention_blocks_code`）；
不满足条件或检测到溢出的行自动回退原 `av_lut_row` / 标量路径。

**状态：性能候选，未晋级默认。** 控制组为上一轮 `QK_SCORE_FUSE` 栈（887.9 ms），
候选仅额外启用 `-DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX`；默认实现未改变。

## 正确性、资源与隔离

- ABBA 四轮 + 独立 profile 共 30 次调用（180 张最终 hidden/K/V 输出）与 manifest
  绑定的独立 CPU 参考**逐字节一致**；`transport=0, status=0, ok=1, backend=2, workers=4`，
  提交 KV 长度均为 512 / 513。
- 栈预算：control 主链/worker 为 5,768 / 2,928 B；candidate 无 profile 为
  6,024 / 2,928 B；candidate profile 为 6,248 / 2,928 B，均低于 8,192 / 4,096 B。
- 构建契约与隔离：`common.test_build_contract` 42/42 通过；dynamic 默认构建的
  114 个函数规范化反汇编一致。

## 无 profile 完整调用

QCS8550 / kalama，显式 transport 1，无客户端投档且未锁频，结果为 ADVISORY。
按 A1 → B1 → B2 → A2 顺序连续运行；rep0 预热、rep1–5 计时，以 host
`(end_ns - start_ns) / 1e6` 计完整 prefill（`L=0, T=512`）wall。

| 轮次 | 测量样本 ms（rep1–5） | p50 ms |
| --- | --- | ---: |
| A1 | 880.922, 886.298, 896.386, 883.225, 895.721 | 886.298 |
| B1 | 802.628, 804.637, 797.627, 788.245, 802.299 | 802.299 |
| B2 | 824.911, 803.673, 809.609, 802.506, 813.638 | 809.609 |
| A2 | 894.439, 889.257, 866.653, 891.452, 886.588 | 889.257 |
| 每臂合并 10 次 | A 范围 866.653–896.386；B 范围 788.245–824.911 | A 887.923 / B 803.151 |

候选减少 **84.772 ms（-9.547%）**，四轮方向一致。

## 独立候选 profile

单独候选 profile 的 rep1–5 host 完整调用 p50/min/max 为
817.035 / 790.872 / 824.957 ms。`L=0` 各字段独立 p50（QTimer / 19,200 ms，
字段有嵌套、不可相加）：

| 字段 | p50 ms |
| --- | ---: |
| BIAS_ROPE | 234.884 |
| QK_WORK（含复合 LUT 读回 64.273） | 146.683 |
| PROJECT（HMX 63.109 + SoA 重定标 65.754） | 127.898 |
| SWIGLU | 93.840 |
| MIDDLE（含 INPUT_ENCODE 59.388、RESIDUAL1 8.013、RESIDUAL2 8.868） | 79.081 |
| PREP（RMS） | 70.714 |
| SOFTMAX_WORK | 25.484 |
| AV_WORK（含 AV_PACK 7.607、AV_REQUANT **7.905**） | **17.836** |
| COMMIT | 13.081 |

## 身份与归档

- control / candidate / profile `build-identity.txt` SHA-256：
  - `c53a6c53febcce4bd8d2b021d1f426c4185544b2690700b261d51a81cf493941`
  - `52d3826d223ced662528340b9747b2bb27c6397ad1b436f8be998fa65604f3da`
  - `6d782673b6bf863669ae36f66a5cc77ca008412abd3079003727363fc45ab054`
- `profile.tsv` SHA-256：`ead7103ec27861b698c4d9153fab63fe08490ef0d7ec22816d691a093c174f88`。
- 归档 `source/t512-av-epilogue-hvx-abba-20261218.tar.gz`，SHA-256
  `56929799a62101490a27ca7cac2c488a905581360e723e77960c892e269068b5`，已登记 manifest。
