# Fixed T512 RoPE 真实 sign 建表与 HVX 向量化 ABBA（R3-P2-01）

## 问题与状态

路线 `qnn_aligned_fixed_a16_v1`；空 KV 的 T512 prefill，之后在位置 512 decode。
根因定位：`fixed_t512.bin` 中的 `rope_sign` 量化常量按 `scale = 2/65535, offset = -32768`
解码，前 32 维全为 `-0.9999847412109375f`、后 32 维全为 `+0.9999847412109375f`，
**并不严格等于 `-1.0f` / `+1.0f`**，导致原有 `sign[i] == ±1.0f` 判断永远为假，
`rope_map` 从未命中，每轮 524,288 个元素均在执行 2 次标量 `double` 除法与 `floor`
（`BIAS_ROPE = 234.884 ms`）。

方案：在显式开关 `-DDECODER_BLOCK_FIXED_T512_ROPE_HVX`（依赖 `ROPE_MAP + ROPE_COS_INTEGER + ROPE_SIN_INTEGER + ROPE_ADD_INTEGER`）下：
1. 新增 `fixed_prefill_rope_map_signs()` 按真实 `c->rope_sign[0]` 与 `c->rope_sign[32]` 建表，保留原 `node_code(code_real(swapped, swap) * (double)sign[i], signed_value)` 精确语义；
2. 校验前 32 维全等于 `sign[0]`、后 32 维全等于 `sign[32]` 后进入 `rope_rows_hvx()`：以纯指针低栈接口用 `Q6_W_vmpye_VwVuh` 精确计算 32-lane Q32 `cos`/`sin` 乘法与护栏（仅不安全 lane 回退 `node_code`），再由 `rope_add_pack_hvx()` 用精确右移 2 位分离进位完成最终加法并 128B 写回。

**状态：性能候选，未晋级默认。** 控制组为上一轮 `AV_EPILOGUE_HVX` 栈（801.8 ms），
候选仅额外启用 `-DDECODER_BLOCK_FIXED_T512_ROPE_HVX`；默认实现未改变。

## 正确性、资源与隔离

- ABBA 四轮 + 独立 profile 共 30 次调用（180 张最终 hidden/K/V 输出）与 manifest
  绑定的独立 CPU 参考**逐字节一致**；`transport=0, status=0, ok=1, backend=2, workers=4`，
  提交 KV 长度均为 512 / 513。
- 栈预算：control 主链/worker 为 6,024 / 2,928 B；candidate 无 profile 为
  6,024 / 3,160 B；candidate profile 为 6,248 / 3,160 B，均低于 8,192 / 4,096 B。
- 构建契约与隔离：`common.test_build_contract` 42/42 通过；dynamic 默认构建的
  114 个函数规范化反汇编一致。

## 无 profile 完整调用

QCS8550 / kalama，显式 transport 1，无客户端投档且未锁频，结果为 ADVISORY。
按 A1 → B1 → B2 → A2 顺序连续运行；rep0 预热、rep1–5 计时，以 host
`(end_ns - start_ns) / 1e6` 计完整 prefill（`L=0, T=512`）wall。

| 轮次 | 测量样本 ms（rep1–5） | p50 ms |
| --- | --- | ---: |
| A1 | 812.564, 801.992, 801.638, 812.360, 802.671 | 802.671 |
| B1 | 592.949, 586.577, 582.661, 598.043, 593.103 | 592.949 |
| B2 | 596.556, 593.084, 592.457, 589.289, 599.164 | 593.084 |
| A2 | 807.548, 800.421, 795.008, 794.697, 785.477 | 795.008 |
| 每臂合并 10 次 | A 范围 785.477–812.564；B 范围 582.661–599.164 | A 801.815 / B 593.016 |

候选减少 **208.799 ms（-26.041%）**，四轮方向一致，完整 T512 prefill 首次跌破 600 ms。

## 独立候选 profile

单独候选 profile 的 rep1–5 host 完整调用 p50/min/max 为
602.012 / 596.257 / 603.387 ms。`L=0` 各字段独立 p50（QTimer / 19,200 ms，
字段有嵌套、不可相加）：

| 字段 | p50 ms |
| --- | ---: |
| QK_WORK（含复合 LUT 读回 64.215） | 145.715 |
| PROJECT（HMX 62.845 + SoA 重定标 66.947） | 129.978 |
| SWIGLU | 93.699 |
| MIDDLE（含 INPUT_ENCODE 58.716、RESIDUAL1 7.855、RESIDUAL2 8.713） | 78.325 |
| PREP（RMS） | 70.229 |
| SOFTMAX_WORK | 25.553 |
| BIAS_ROPE | **19.460**（上一轮 234.884 ms，**12.1×**） |
| AV_WORK（含 AV_PACK 7.629、AV_REQUANT 7.921） | 17.800 |
| COMMIT | 13.125 |

## 身份与归档

- control / candidate / profile `build-identity.txt` SHA-256：
  - `cf815e6eeecf3b5bab1147d879c0e430c5697ea494eb5f68c37f90a056254137`
  - `b7b44b63b48008cc0b8e493b2131f9cc9a60d2e855c6cfbcad85182b901cc93d`
  - `7e1744272194c251d03f7612fef61bafa71217d056a279860285797624e4e4b2`
- `profile.tsv` SHA-256：`5cf933f7b8813d949524e7ad4f08b4036e8694b70288cd3dc54905f15cf9ddb1`。
- 归档 `source/t512-rope-hvx-abba-20261218.tar.gz`，SHA-256
  `0904258a22cabdff87cbc6f38c513fce54e7b075066ee84a18ff46f74a60b57d`，已登记 manifest。
