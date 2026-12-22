# fixed P2 RoPE 子阶段 profile

## 范围与身份

本轮只为 fixed P2 长 KV decode 增加 profile 计时，不改变算术路径：KV 3968→4096；每个 repetition 128 次完整调用，rep0 为 warm-up，统计 rep1–5。设备为 QCS8550 / kalama，transport 1，SDK 为 Hexagon SDK 6.6.0.0。

- source commit `9bfd71c9073678c23c8b47422ffba3dbc7bec99f`；fixed route 使用 `qnn_burst_vote_softmax_lut_softmax_lut_max_hvx_attn_scale_mask_lut_qk_fast_code_qk_unroll4_qk_reduce4_qk_headpair_proj_fast_code_proj_multiplier_cache_softmax_fast_code_softmax_recip_sum_qk_prefetch`。
- profile build host/skel SHA-256：`129b9a6b866b5d86a3965d0f42a8ecb23bafd20e2dcb2891a5644aa568838982` / `e0f9cd8de91c61699aa64e22f29f3296c41468e199ad0992a75210036e3d23f0`。输入 weights、hidden、C4096、prefix K/V 均与 manifest 哈希一致；输出 K/V/hidden SHA-256 与既有 P2 fixed 输出一致。
- device bundle verifier 通过。build identity、源文件、输入、原始 `profile.tsv`、steps 和 device snapshots 见[归档](../../../artifacts/qnn-evidence/fixed-p2-rope-op-profile-20261216.tar.gz)，SHA-256 `a95282256a7bc7f962c34a72f0c0e61990f000e393eee23bc041675b57728d16`，已登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。

## 观测

qtimer 为 19.2 MHz。下表均为每个 128-call repetition 汇总后的 P50；子阶段为嵌套计时，不应与外层段相加：

| profile 段 | P50 (ms / 128 calls) | 含义 |
| --- | ---: | --- |
| PROJECT | 208.120833 | projection 外层阶段 |
| BIAS_ROPE | 83.142813 | V BiasAdd 与 Q/K RoPE 的外层区间；Q/K BiasAdd 在 MIDDLE |
| QKV_BIAS_WORK | 6.688281 | Q、K、V 三个 BiasAdd 的嵌套时间总和 |
| ROPE_WORK | 82.264167 | Q 与 K RoPE 总时间 |
| ROPE_SWAP_WORK | 0.462604 | Q/K half-swap |
| ROPE_SIGN_MUL_WORK | 25.555833 | sign 乘法 |
| ROPE_COS_MUL_WORK | 25.395104 | cos 乘法 |
| ROPE_SIN_MUL_WORK | 25.552396 | sin 乘法 |
| ROPE_ADD_WORK | 4.978646 | 两个 RoPE 分支的加法 |
| KV_CONVERT | 0.353594 | 新 KV 行转换 |
| ATTENTION | 310.090365 | 完整 attention 外层阶段 |

三个 `fixed_mul_codes` 子阶段合计约占 RoPE 计时的 93%；swap copy 不构成瓶颈。QKV BiasAdd 总计约为 6.69 ms/128 calls，而 RoPE 为 82.26 ms/128 calls。独立子段和外层 qtimer 计时存在少量边界/探针开销，报告为诊断量，不作加和。

## 推断与下一实验

代码中 Q RoPE 每次处理 14 个 query heads（896 codes，head width 为 64），K RoPE 处理 2 个 KV heads（128 codes）；sign/cos/sin 的右操作数均以 64-code head 为 period 重复。当前 `fixed_mul_codes` 对每个输出元素执行右操作数解码。三个乘法子段耗时接近，支持验证一个窄候选：显式开关下先按 64-code period 预解码右操作数，再保持每个输出原有 `left * right / out.scale` 与舍入顺序不变。预计 Q RoPE 的右操作数重复 14 次，K RoPE 重复 2 次。

该 profile 是 fixed 单臂诊断，不是 QNN/fixed A/B，也未记录 HTP/DSP frequency；不更新正式 QNN 性能差距或对齐结论。下一轮需先做精确码级回归，再以同一 P2 输入执行交错完整调用 A/B；未证实稳定收益时撤回候选。
