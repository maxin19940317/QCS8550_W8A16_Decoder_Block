# Fixed T512 QK + Score 精确码域复合 LUT 融合 ABBA（R3-P2-03）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
假设：原路径先在 `fixed_prefill_hmx_qk` 中经 `qk_codes` LUT 生成 1,838,592 个有效
causal QK 码，再由 `fixed_prefill_qk_score_lookup` 逐码查 `score_table` 写入
`p->score`（独立 profile 中 `SCALE_MASK_WORK = 76.764 ms`）。新增显式开关
`-DDECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE`（依赖 `FIXED_T512 + SCORE_LUT + QK_BLOCK_LUT`）：
在非 `QK` dump 模式下调用 `fixed_prefill_hmx_qk_score()`，将 `qk_codes` 缓存升级为
精确复合表 `score_table[attention_blocks_code(...)]`（cache key 纳入 `score_table`），
miss 与非 LUT 回退同样精确查 `score_table[raw_code]`，从而一步输出最终 `score`、
完全消除 `SCALE_MASK_WORK` 二次查表与中间物化。

**状态：性能候选，未晋级默认。** 控制组为 R3 冻结的 974 ms 基线，候选仅额外启用
`-DDECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE`；`FIXED_T512_DUMP_QK` 仍走原非融合入口，
默认实现未改变。

## 正确性、资源与隔离

- ABBA 四轮 + 独立 profile 共 30 次调用（180 张最终 hidden/K/V 输出）与 manifest
  绑定的独立 CPU 参考**逐字节一致**；`transport=0, status=0, ok=1, backend=2, workers=4`，
  提交 KV 长度均为 512 / 513。
- 栈预算：control 主链/worker 为 5,760 / 2,928 B；candidate 无 profile 为
  5,768 / 2,928 B；candidate profile 为 5,976 / 2,928 B，均低于 8,192 / 4,096 B。
- 构建契约与隔离：`common.test_build_contract` 42/42 通过；dynamic 默认构建的
  114 个函数规范化反汇编一致。

## 无 profile 完整调用

QCS8550 / kalama，显式 transport 1，无客户端投档且未锁频，结果为 ADVISORY。
按 A1 → B1 → B2 → A2 顺序连续运行；rep0 预热、rep1–5 计时，以 host
`(end_ns - start_ns) / 1e6` 计完整 prefill（`L=0, T=512`）wall。

| 轮次 | 测量样本 ms（rep1–5） | p50 ms |
| --- | --- | ---: |
| A1 | 973.981, 989.343, 966.212, 969.418, 952.224 | 969.418 |
| B1 | 889.931, 895.806, 893.143, 892.553, 886.309 | 892.553 |
| B2 | 895.676, 874.356, 900.468, 908.371, 881.821 | 895.676 |
| A2 | 966.682, 973.991, 965.513, 953.263, 971.300 | 966.682 |
| 每臂合并 10 次 | A 范围 952.224–989.343；B 范围 874.356–908.371 | A 968.050 / B 892.848 |

候选减少 **75.202 ms（-7.768%）**，四轮方向一致，完整 T512 prefill 首次跌破 900 ms。

## 独立候选 profile

单独候选 profile 的 rep1–5 host 完整调用 p50/min/max 为
903.960 / 867.471 / 913.063 ms。`L=0` 各字段独立 p50（QTimer / 19,200 ms，
字段有嵌套、不可相加）：

| 字段 | p50 ms |
| --- | ---: |
| BIAS_ROPE | 230.180 |
| QK_WORK（含复合 LUT 读回 64.262） | 146.267 |
| PROJECT（HMX 63.431 + SoA 重定标 64.393） | 127.986 |
| AV_WORK（含 AV_REQUANT_WORK 96.382） | 106.862 |
| SWIGLU | 91.892 |
| MIDDLE（含 INPUT_ENCODE 61.114、RESIDUAL1 7.719、RESIDUAL2 8.776） | 79.983 |
| PREP（RMS） | 70.678 |
| SOFTMAX_WORK | 25.644 |
| SCALE_MASK_WORK | **0.000**（已融合消除） |
| COMMIT | 13.228 |

## 身份与归档

- control / candidate / profile `build-identity.txt` SHA-256：
  - `4e7d1ad248f7b8577a7651daacd70892b4676e76378200932cafd2b5228fe15d`
  - `eeeef83ed80f7b50727090e085bf5e662f884f566927b1af97b0453104e580d1`
  - `44597a02dbd07bf11f47edb117ca87d48e68c57a2d57c18de50b3869b465ca51`
- `profile.tsv` SHA-256：`386d6df1aad09fdcfc0107952cf1460fb940ad5d423d90515198286564412d78`。
- 归档 `source/t512-qk-score-fuse-abba-20261218.tar.gz`，SHA-256
  `1f54e91ea1c577d1666e5afed9b02670d018f370e0350f018a69b76b788df40b`，已登记 manifest。
