# R9 Execution Backlog 实测证据与 Agent Handoff 报告（连续 Decode 对照 + Hardware User DMA 突破 71.46 ms）

- **日期**：2026-12-20
- **Route / 设备 / SDK**：`qnn_aligned_fixed_a16_v1`，QCS8550（`kalama`，`--transport 1`），Hexagon SDK 6.6.0.0 / Tools 19.0.07（v73，128B HVX，4 workers）
- **冻结历史基线（保持不变）**：`MAX/MASK T512 = 80.870521 ms`，`RMS_EXACT_ROOT_ONCE` 登记为 `REJECT`（保留 `RMS_HVX_SUM`）
- **本轮新获胜工程候选**：**`MAX/MASK + PROJ_WEIGHT_DMA_SYNC`（Variant B）** — 两组无插桩 ABBA（n=20/arm）实测 T512 **`p50 = 71.461224 ms`**（`min 68.829 / p95 72.538 / max 72.652 ms`，**400/400 完胜**，超额击穿 80 ms 近期目标）；`T1` `6.394 ms`（`-0.48%`）；配对 `T512+T1` **`77.923 ms`**（**`-9.672 ms / -11.042%`，400/400 完胜**）。
- **默认路径与生产门禁状态**：默认路径未替换；生产总验收仍 `BLOCKED`（正式 release commit/默认配置、真实 17 节点 HTP dump、unsigned PD 外部运行库栈高水位、长时热稳态测试）。

---

## 一、第一阶段：`R9-P2-01`（连续自回归 Decode 对照与三指标体系）与 `R9-P2-02` 定级修正

### Finding：`R9-P2-01` — `MAX/Base` (C) vs `MAX/MASK` (D) 独立连续 Decode（`short` / `long`）
- **Status**：**CLOSED（证实 `RMS_MASK_FALLBACK` 无 T1 因果退化）**（Evidence: `RAW`）
- **原始路径**：`build/r9-decode-ab-20261220/{a1,b1,b2,a2}/{short,long}/raw/steps.tsv`（ABBA 交错，使用 `build/r8-max-mask-20261220/{max-base,max-mask}`）
- **三指标汇总**（统一 `p95/p99 = nearest-rank ceil(q*n)`）：

| 工作负载指标 | C (`MAX/Base`) | D (`MAX/MASK`) | 变化 |
| --- | --- | --- | ---: |
| **1. Prefill T512**（R8 ABBA, n=20/arm） | `p50 81.449 / p95 83.088 ms` | **`p50 80.871 / p95 81.634 ms`** | **`-0.578 ms (-0.710%)`** |
| **2a. Continuous `short` Decode**（L=0..511, **n=5,120/arm**） | `p50 6.1632 / p95 7.1265 / p99 8.4202 / max 13.4454 ms`（全序列 `3179.259 ms`） | **`p50 6.1270 / p95 7.0196 / p99 8.4154 / max 14.0543 ms`**（全序列 `3168.987 ms`） | **`-0.0363 ms (-0.589%)`** |
| **2b. Continuous `long` Decode**（L=3968..4095, **n=1,280/arm**） | `p50 17.3198 / p95 19.9284 / p99 20.2535 / max 34.9110 ms` | `p50 17.8988 / p95 18.3766 / p99 19.0350 / max 21.6378 ms` | `p50 +0.579 ms`，`p95 -1.55 ms / p99 -1.22 ms / max -13.27 ms` |
| **3. Paired `T512+T1`**（同 rep 配对, n=20/arm） | `p50 87.811 / p95 89.889 ms` | **`p50 87.681 / p95 88.418 ms`** | **`-0.130 ms (-0.149%)`** |

- **结论**：`RMS_MASK_FALLBACK` 仅作用于 `fixed_prefill.c`；5,120 次连续 `short` decode 中 `MAX/MASK` 反而略快 `-0.589%`，证实 R8 中 `n=20` 单点 `T1 +0.458 ms` 为未锁总线波动而非 `MASK` 因果回归。
- **`R9-P2-02` 证据定级修正**：30 轮压测已正式归类为 **`short-burst PASS`**（5 组 × 6 轮 = 60 次定时 RPC，总定时活跃 `2.700 s` / 跨度 `51.973 s`，峰值 `nspss-1` 温升 `+1.2 °C`，不宣称长时热稳态）。

---

## 二、第二阶段：`R9-P2-04` — Projection Weight Dataflow 专项（`COPY4` vs `DMA_SYNC` vs `DMA_ASYNC`）

### 1. Hexagon SDK 6.6.0.0 DMA 能力与 VTCM 容量审计
- **真实硬件 API**（均验证自本地 SDK 6.6.0.0 / Tools 19.0.07）：
  - `hexagon_protos.h:8357-8385`：`Q6_dmstart_A`（`dmstart(Rs32)`）、`Q6_R_dmwait`（`dmwait`）、`Q6_R_dmpoll`；
  - `hexagon_udma_descriptor_type0_t`（`srcbypass = ON` 绕过 L2 直达 VTCM，`dstbypass = OFF`，`order = ORDER`，`dstate` 完成态校验 + `HEXAGON_UDMA_DM0_STATUS_ERROR` 错误检查）；
  - `qurt_user_dma.h`：`qurt_user_dma_dmsyncht()`；
  - 权重在 `prepare` 阶段完成 `qurt_mem_cache_clean`，确保 DDR 侧对 DMA 引擎可见；`stream_fail` 在所有错误分支执行 `if (dma_inflight) (void)Q6_R_dmwait()` 后再释放资源。
- **实机权限验证**：在 QCS8550 unsigned PD 上，`DMA_SYNC` 与 `DMA_ASYNC` 均正常执行，0 权限异常，**全部 18 轮 × 36 = 648 / 648 张输出 100% 逐字节一致**。
- **静态栈审计**：`COPY4`、`DMA_SYNC`、`DMA_ASYNC` 三者无插桩构建完全一致（main **`5,960 / 8,192 B`**，worker **`3,240 / 4,096 B`**，`budget_status=UNVERIFIED`）；profile 构建均为 main `6,320 / 8,192 B`、worker `3,240 / 4,096 B`。

### 2. 三变体独立无插桩 ABBA 实测（`MAX/MASK` 同工作点，n=20/arm，保留 4-worker + `CHUNK256` + `FFN_GROUP4`）

原始路径：`build/r9-dma-20261220/{sync,sync2,async-s1,async-s2}-{a1,b1,b2,a2}/prefill/raw/steps.tsv`：

| 对比实验（n=20/arm） | 指标 | Variant A (`COPY4`) | 候选 Variant | 净变化 | Pairwise B<A |
| --- | --- | --- | --- | ---: | ---: |
| **A vs B (`DMA_SYNC`)** | **T512** | `min 78.464 / p50 80.964 / p95 81.420 / max 81.508` | **`min 68.829 / p50 71.461 / p95 72.538 / max 72.652`** | **`-9.503 ms (-11.737%)`** | **400 / 400** |
| **A vs B (`DMA_SYNC`)** | **T1** | `p50 6.425 / p95 6.937 / max 7.057` | **`p50 6.394 / p95 7.283 / max 7.310`** | **`-0.031 ms (-0.480%)`** | 206 / 400 |
| **A vs B (`DMA_SYNC`)** | **Paired `T512+T1`** | `p50 87.595 / p95 88.287` | **`p50 77.923 / p95 79.418`** | **`-9.672 ms (-11.042%)`** | **400 / 400** |
| **A vs C (`DMA_ASYNC`)** | **T512** | `p50 80.783 / p95 81.470` | `p50 76.948 / p95 78.415` | `-3.835 ms (-4.748%)` | 396 / 400 |
| **A vs C (`DMA_ASYNC`)** | **Paired `T512+T1`** | `p50 87.250 / p95 88.481` | `p50 83.288 / p95 85.045` | `-3.962 ms (-4.541%)` | 390 / 400 |

### 3. `PRODUCER_PROFILE` 机制归因（解释为何 `DMA_SYNC` 领先 `DMA_ASYNC` 5.5 ms）

| 独立 Profile 字段（rep1..5 p50, ms） | Variant A (`COPY4`) | **Variant B (`DMA_SYNC`)** | Variant C (`DMA_ASYNC`) |
| --- | ---: | ---: | ---: |
| `PROJECT` | `22.041` | **`13.775`**（`-8.27 ms`） | `18.400` |
| `QKV_BIAS_WORK`（Producer） | `21.373` | `13.074` | **`10.869`** |
| `PROJ_WEIGHT_COPY` | `9.663` | **`1.676`**（`-8.0 ms`） | **`0.161`** |
| **`ROPE_WORK`（3-Worker Tail Join）** | `0.627` | **`0.660`**（零尾膨胀） | **`7.575`**（+6.9 ms 暴涨） |

- **根因**：`DMA_SYNC` 通过 `srcbypass=ON` 以 ~14.8 GB/s 硬件带宽把 24.75 MiB 权重直搬 VTCM（仅 `1.676 ms`）且不污染共享 L2，Producer 耗时（`13.07 ms`）与 3 个并发 HVX Consumer 节奏完美匹配（尾等待仅 `0.660 ms`）；而 `DMA_ASYNC` 虽然将 Producer 压到 `10.87 ms`，但后台持续 DMA 与 3 个并发 HVX Consumer 激烈争抢 DDR/AXI 总线，反将 Consumer 拖慢至 `18.4 ms`（`ROPE_WORK` 暴涨至 `7.575 ms`）。
- **决策**：**RETAIN Variant B（`-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC`）**；**REJECT Variant C（`PROJ_WEIGHT_DMA_ASYNC`）**；保留 4-worker、`CHUNK256`、`FFN_GROUP4`、`RMS_HVX_SUM` 与独立 Scalar Oracle。

---

## 三、归档登记与未验证事项

- **归档路径**：`artifacts/source/r9-execution-20261220.tar.gz`（SHA-256 `9d4bc46e7e278f2e1e12b24fb0300634b8f2c70be5c686b2cadc01510cbd1369`，已登记至 `artifacts/manifest.sha256`）。
- **未验证与生产阻断项**：`R9-P1-01`（正式 release commit + 真实 17 节点 HTP dump）、`R9-P1-02`（运行期外部函数栈高水位）、`R9-P1-03`（生产级可恢复客户端与多 session 仲裁）、`R9-P1-04`（10–30 分钟长时热稳态 + 功耗实测），以及 `DMA_SYNC` 在 `TURBO` 工作点与长时压测下的复核。
