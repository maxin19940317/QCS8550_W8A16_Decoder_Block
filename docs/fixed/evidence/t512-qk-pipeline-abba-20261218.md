# T512 Prefill `QK_PIPELINE`（HMX Producer + 3-Worker LUT Gather 异步流水线）实测证据报告

## 1. 目标场景、路线与基线身份

- **路线与场景**：`qnn_aligned_fixed_a16_v1`，T512 Prefill（含紧随其后的 1 次 `T=1` decode 校验）
- **控制组（Control A）**：已验证的 `PROJ_PIPELINE` 310 ms 候选栈（见 `docs/fixed/evidence/t512-proj-pipeline-abba-20261218.md`）
- **唯一变化因素（Candidate B）**：在控制组基础上仅追加 `-DDECODER_BLOCK_FIXED_T512_QK_PIPELINE`（依赖 `-DDECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE`、`-DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT`、`-DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE`）
- **设备与时钟口径**：QCS8550（`kalama`），`--transport 1`，时钟未锁频（ADVISORY）；无 profile 完整调用壁钟 A1 → B1 → B2 → A2 交替采样，另有独立 `--profile` 构建仅用于阶段归因。
- **输入与参考**：`build/task-8f-next2-device-clean`（4 份输入文件匹配 `artifacts/manifest.sha256`），CPU 参考 `build/rms-reference-refresh-20261218`。

## 2. 假设与实现要点

- **瓶颈**：在 `310.290 ms` 基线中，`QK_WORK` 占 `52.862 ms`，其中主线程串行执行的 `ROPE_COS_MUL_WORK`（`qk_readback_lut` 标量 LUT 查表回写）占 `36.640 ms`。
- **候选改变**：
  1. 在 `struct fixed_prefill_hmx` 预分配 128B 对齐的 `qk_blocks`（`14 × 64 × 512 × 4 B = 1.75 MiB`，按逆序在 `destroy` 中释放），并将 `qk_pipe` 上下文与 `col_fix[512]` 置于堆结构体中避免主线程栈膨胀；
  2. 复用 `fixed_pool_bg_begin(pool, FIXED_BG_OP_QK_PIPE, h)` / `fixed_pool_bg_join(pool)` 直接静态符号派发（零间接调用 `callr`）；
  3. 主线程作为 HMX Producer，逐 `head` 执行 HMX QK 并将 HVX 合并后的 `blocks` 写入 `h->qk_blocks`（`col_fix` 使用 `memcpy` 避免非 128B 对齐结构体地址截断），完成一头即 `__ATOMIC_RELEASE` 发布 `ready_heads = head + 1`；
  4. 3 个永久后台 worker 将每个 `head` 的 64 行切分为 22/21/21 行，轮询 `ready_heads` 并发执行整 32-lane LUT 范围检查与 32-bit 双码合并写回 `score`（miss 回退精确 `qk_product_code` + `score_table`）；
  5. 任何异常、非 `lut_eligible` 或 `key_sum` 越界均保持原有精确回退与失败原子性（始终先置 `producer_done = 1` 再 `fixed_pool_bg_join`）。
- **通过门槛**：100% 逐字节匹配 CPU 参考（全部 `hidden_out`/`k`/`v`），静态栈满足 8,192 B / 4,096 B 限制，完整无 profile 调用显著下降且目标击穿 300 ms。

## 3. 正确性与资源门

- **真机逐字节正确性**：`A1`、`B1`、`B2`、`A2`、`b_profile` 共 5 轮 × 12 次调用 × 3 张张量 = **180/180 张输出（`prefill` 与 `next` 的 `hidden_out`/`k`/`v`）与 CPU 参考 100% 逐字节一致**（`status=0, transport=0, ok=1`）。
- **静态栈审计（`stack_audit.py`）**：
  - Control A：main `6,320 / 8,192 B`，worker `3,248 / 4,096 B`（PASS）
  - Candidate B：main `6,920 / 8,192 B`，worker `3,248 / 4,096 B`（PASS）
  - Candidate `--profile`：main `7,096 / 8,192 B`，worker `3,248 / 4,096 B`（PASS）
- **构建契约测试**：`python3 -m unittest common.test_build_contract` 42/42 PASS。

## 4. 完整调用无 Profile ABBA 实测结果（ADVISORY，未锁频）

每臂 2 轮 × 5 次有效采样（`rep1..5`，`rep0` 为预热），汇总 10 次测量：

| 臂 | 轮次 p50 (ms) | 汇总 10 次 p50 (ms) | min (ms) | max (ms) | 相对 Control A |
| --- | --- | --- | --- | --- | --- |
| Control A (`PROJ_PIPELINE`) | A1 `310.981` / A2 `309.599` | **310.290** | 306.306 | 313.455 | 基线 |
| Candidate B (`+QK_PIPELINE`) | B1 `284.809` / B2 `283.760` | **284.668** | 280.761 | 287.061 | **-25.622 ms (-8.257%)** |

各轮完整 `rep0..5` 样本（ms）：
- `A1`: `351.086`, `306.306`, `310.981`, `308.777`, `311.664`, `313.117`
- `B1`: `324.864`, `284.809`, `283.659`, `285.461`, `284.526`, `286.288`
- `B2`: `318.522`, `285.748`, `280.761`, `283.760`, `283.505`, `287.061`
- `A2`: `345.340`, `313.455`, `308.910`, `309.142`, `311.884`, `309.599`

## 5. 独立 Profile 阶段归因（`b_profile`，`L=0`，`rep1..5` 各列独立 p50，不作相加）

`host_wall_ms`：p50 `279.459 ms`（min `264.307`，max `282.807`）。主要阶段：
- `PROJECT`：`71.400 ms`（`QKV_BIAS_WORK` `69.136 ms`，`ROPE_WORK` 尾等待 `2.071 ms`）
- `PREP`（RMSNorm）：`40.457 ms`
- `SWIGLU`：`39.642 ms`
- `SOFTMAX_WORK`：`24.332 ms`
- **`QK_WORK`：`24.214 ms`**（相对基线 `52.862 ms` 下降 **`-28.648 ms / -54.2%`**）
- `MIDDLE`：`22.607 ms`（`INPUT_ENCODE` `3.320 ms`）
- `BIAS_ROPE`：`19.114 ms`
- `AV_WORK`：`13.719 ms`（`AV_REQUANT_WORK` `7.940 ms`，`AV_PACK_WORK` `4.007 ms`）
- `COMMIT`：`12.638 ms`
- `RESIDUAL1_WORK` / `RESIDUAL2_WORK`：`7.627 ms` / `8.759 ms`

## 6. 归档与身份登记

- **归档路径**：`artifacts/source/t512-qk-pipeline-abba-20261218.tar.gz`
- **SHA-256**：`acfd0c1400b381a9482103e7c3b30b17a76ef513230bd8c96d0c466025eb0d34`（已登记至 `artifacts/manifest.sha256`）

## 7. 结论状态与未验证项

- **当前状态**：`性能候选`（已通过显式开关验证，未改默认路径）
- **未验证项（合入生产默认前仍需闭环）**：
  - 锁频条件下的重复性复测；
  - 真实 QNN 设备 Tensor Dump 逐码值对比（当前为 `UNVERIFIED`）；
  - 完整 `short`/`long` decode 正式验收包与 `MEMORY_TRACE` 栈复核。
