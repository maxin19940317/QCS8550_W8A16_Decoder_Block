# Fixed T512 RoPE 加法纯整数移位 ABBA

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
假设：RoPE 的 `add_code` 逐元素调用 `floor(ldexp((double)sum, exponent - 15) + 0.5)`，
当 `1 <= shift <= 52`（或 `shift == 0`）且 `|sum| < 2^52` 时，与纯整数算术右移
`(sum + (1LL << (shift - 1))) >> shift` 逐位恒等；新增显式开关
`-DDECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER` 消除逐元素 `ldexp + floor` 软件库调用，
可降低 `BIAS_ROPE` 与整块 wall。

**状态：性能候选，未晋级默认。** 控制组为上一轮 `RMS_HVX` 栈，候选仅额外启用
`-DDECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER`；默认实现未改变。

## 正确性与资源

- ABBA 四轮 + 独立 profile 共 30 次调用（180 张最终 hidden/K/V 输出）与 manifest
  绑定的独立 CPU 参考**逐字节一致**；`transport=0, status=0, ok=1, backend=2, workers=4`，
  提交 KV 长度均为 512 / 513。
- 栈预算：control / candidate 主链/worker 均为 5,712 / 1,976 B；profile 为
  5,912 / 1,976 B，均低于 8,192 / 4,096 B。

## 无 profile 完整调用

QCS8550 / kalama，显式 transport 1，无客户端投档且未锁频，结果为 ADVISORY。
按 A1 → B1 → B2 → A2 顺序连续运行；rep0 预热、rep1–5 计时，以 host
`(end_ns - start_ns) / 1e6` 计完整 prefill（`L=0, T=512`）wall。

| 轮次 | 测量样本 ms（rep1–5） | p50 ms |
| --- | --- | ---: |
| A1 | 1237.089, 1236.286, 1241.203, 1233.756, 1218.667 | 1236.286 |
| B1 | 1188.692, 1207.340, 1159.987, 1174.014, 1192.901 | 1188.692 |
| B2 | 1201.940, 1176.977, 1171.386, 1197.911, 1172.805 | 1176.977 |
| A2 | 1251.024, 1237.657, 1227.861, 1230.977, 1224.465 | 1230.977 |
| 每臂合并 10 次 | A 范围 1218.667–1251.024；B 范围 1159.987–1207.340 | A 1235.021 / B 1182.834 |

候选减少 **52.186 ms（-4.226%）**，四轮方向一致。

## 独立候选 profile

单独候选 profile 的 rep1–5 host 完整调用 p50/min/max 为
1183.703 / 1168.668 / 1193.976 ms。`L=0` 各字段独立 p50（QTimer / 19,200 ms，
字段有嵌套、不可相加）：

- `BIAS_ROPE`：**234.550 ms**（上一轮 277.554 ms，-43.0 ms）
- `MIDDLE`：**193.193 ms**（`INPUT_ENCODE` 61.424 ms、`RESIDUAL1_WORK` 62.261 ms、`RESIDUAL2_WORK` 66.626 ms）
- `QK_WORK` / `AV_WORK`：139.635 / 107.497 ms
- `PROJECT`：129.767 ms（`QKV_BIAS_WORK` 63.305 ms、`ROPE_WORK` 67.033 ms）
- `SWIGLU`：93.453 ms；`ATTENTION`（Q/K/V bias add）：91.522 ms；`PREP`（RMS）：70.487 ms

## 身份与归档

- control / candidate / profile `build-identity.txt` SHA-256：
  - `238d4f67c86d93d2b926f2bf80a68582034bd3a332c69b11c8ebf8fe7c63097b`
  - `ade24ef7312d1bba0b2df9cd305c62b8455f3c5f2698bbeb65865ac69df23903`
  - `c6eecc525a84828cede5cff045055b792c7e71bb299fda40a685647094e74695`
- `profile.tsv` SHA-256：`6ae429b030c6e9920a82c54e069cd19ed1fdb1d78a69ead82dcb6285003fa7f9`。
- 归档 `source/t512-rope-add-integer-abba-20261218.tar.gz`，SHA-256
  `bd8c4d3cff3dcad58188ee2ce6124f72d415d9ecf97bd279afa6ac6049e2415a`，已登记 manifest。
