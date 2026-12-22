# SM8550 W8A16 Decoder Block R11 执行交接报告（2026-12-20）

- **依据文档**：`AGENTS.md`、`.agents/AGENTS.md`、`docs/fixed/review/SM8550_W8A16_CODE_REVIEW_R10.md`、`docs/fixed/review/R10_KNOWLEDGE_DELTA.md`
- **基线提交（HEAD）**：`7c218fbcf0faf7e0ebf7f3e962a404355407c3ee`（分支 `qnn-fixed-hmx`，未提交候选工作区；未创建提交、未推送、未修改默认发布路径、未修改 `.agents/` 正式 Skill Library）
- **目标设备**：QCS8550 / SM8550（`kalama`，`soc_id=603`，`qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，Hexagon v73，SDK `6.6.0.0`，Tools `19.0.07`）
- **边界声明**：本报告覆盖单层量化 decoder block（`qnn_aligned_fixed_a16_v1`），不代表整模型端到端 TTFT 或 token 吞吐；`70 ms` P50 为近期研发探索目标，不构成性能承诺。所有优化均保持显式 opt-in 开关，**未放宽任何数值阈值、正式构建门禁或 `8192 B / 4096 B` 栈预算**。

---

## 1. 冻结基线与历史淘汰登记

| 项 | 配置 / 工作点 | T512 P50 (ms) | 状态 | 说明 |
|---|---|---:|---|---|
| **R10 冻结工程基线** | **`MAX/MASK + DMA_SYNC`** | **`71.461224`**（R11 加固后复测 `71.527`） | **FROZEN / RETAIN（候选）** | 本轮第一/二阶段唯一主对照锚点 |
| **R9 回退基线** | **`MAX/MASK + COPY4`** | **`80.870521`**（R11 复测 `80.813`） | **FROZEN / ROLLBACK** | 完整保留无退化回退路径 |
| **已淘汰异步方案** | `MAX/MASK + DMA_ASYNC` | `76.947604`（R9/R10 实测） | **REJECT** | 相对同步方案劣势显著，本轮未重复实施 |
| **其他历史淘汰项** | `EXACT_ROOT_ONCE`、`LUT8`、`GROUP8`、`CHUNK512`、`COPY8`、单线程 `PROJ_TILE_FUSE` | — | **REJECT** | 均未重复实施 |

---

## 2. R11 阶段交付总表（验证状态与实验决定严格分离）

| ID | 级别 | 验证状态 | 证据等级 | 实验决定 | 核心摘要 |
|---|---|---|---|---|---|
| `R10-P1-01` | P1 | **PASS**（宿主契约与 Mutation） | `REPLAY-HOST` / `STATIC` | **RETAIN** | `src/fixed/host/fixed_call.h` 新增文档化固定路线业务拒单 allowlist 并收紧非 OK 信封（`backend==0 && workers==0`）；`r10_host_contract_probe.py` clean `exit=0`（status `999` → `UNKNOWN=3`, `poison=1`, `rpc_calls=1`），Mutation `-DFIXED_CALL_MUTATION_SKIP_STATUS_ALLOWLIST` 精确捕获 `exit=1` |
| `R10-P1-02` | P1 | **PARTIAL**（代码加固 + 宿主故障注入 PASS；SDK 未导出 user-mode `dmsyncht` 硬件复位） | `STATIC` / `REPLAY-HOST` / `RAW` | **RETAIN（同步候选）** | `src/fixed/dsp/fixed_prefill_hmx.c` 新增 `FIXED_HMX_DMA_IDLE / INFLIGHT / FAILED_UNDRAINED` 状态机，未证实 DM0 静止前**禁止释放 VTCM / 描述符 / 权重缓冲**（隔离防 UAF）；首/中/末 tile 错误与异步错误排空故障注入全 `PASS` |
| `R10-P1-03` | P1 | **PASS（`fixed.c` 宿主完整集成与真机运行 PASS；正式上层推理框架/SSR 待集成）** | `STATIC` / `REPLAY-HOST` / `RAW` | **RETAIN** | `decoder_block_fixed_client` 新增显式生命周期态（含 `RELEASE_PENDING` vs `CLOSE_UNKNOWN` 区分，禁止对 `CLOSE_UNKNOWN` 句柄重复 `release`）与 `open/load/truncate/write_kv/read_kv` 封装，并已完整集成至 `src/fixed/host/fixed.c` |
| `R10-P1-04` | P1 | **BLOCKED** | `STATIC` / `RAW` | **DEFER 晋级** | ① 无真实 QNN HTP 17 节点 dump 与正式发布提交授权；② QuRT v73 头文件无用户态栈高水位查询 API，`stack_audit.py --strict` 仍因未知外部符号退出 `2`（主 `5832–5960/8192 B`、worker `3240–3320/4096 B`，运行时高水位 `UNVERIFIED`）；③ USB 供电下 `battery/power_now` 恒定 `83502242` 无独立 CDSP 功耗 |
| `R10-P2-02` | P2 | **PASS** | `DERIVED` / `STATIC` | **RETAIN** | 修正单次 T512 静态权重逻辑搬运量：**`40,828,928 B`（`38.9375 MiB`）、`1,176` 描述符**（QKVO `512` + FFN `664`）；`1.675625 ms` 对应建模逻辑有效速率 `24.37 GB/s (22.69 GiB/s)`，严禁称为实测物理 DDR 带宽；`DMA_ASYNC` 尾等待增长定级为 `HYPOTHESIS`（非已证实 DDR/AXI 争用），`DMA_ASYNC` `PROJ_WEIGHT_COPY` 仅代表 kick/wait 开销 |
| `R10-P2-03` | P2 | **PASS（测量完成；长上下文权衡如实披露）** | `RAW` | **RETAIN `DMA_SYNC`** | 补齐 `DMA_SYNC` 独立连续 `short/long` Decode 与 `TURBO + DMA_SYNC` 独立 2x ABBA（按 token、位置桶、序列 sum 与 span 全口径报告） |
| `R10-P2-05 (ActPack)` | P2 | **PASS** | `RAW` | **RETAIN（opt-in 候选）** | `DMA_SYNC + PROJ_ACT_PARALLEL`：T512 **`71.309 → 68.440 ms`**（`-2.870 ms`，`396/400`，`288/288` EXACT），主栈反降至 `5832/8192 B`，`short` Decode 零退化（`-0.011 ms`），`long` Decode token p50 `+0.241 ms (+1.25%)`（如实记录为序列级权衡） |
| `R10-P2-05 (SwiGLU)` | P2 | **PASS** | `RAW` | **RETAIN（opt-in 候选，需补独立 Decode/持续验证后定级）** | 新增显式 opt-in 开关 `-DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT`（128 KiB `silu` 表驻留 VTCM + `Q6_vgather_ARMWw` + `Q6_Vh_vdeal_Vh`）：单因子 T512 **`71.157 → 64.644 ms`**（`-6.513 ms / -9.15%`，`400/400`），组合 `DMA_SYNC+ACT_PARALLEL+SWIGLU_VTCM_LUT` 达 **`62.082 ms`**（`-6.676 ms`，`400/400`，配对 `T512+T1` `68.631 ms`），`288/288` EXACT，worker 栈 `3320/4096 B` |
| `R10-P2-05 (RMSNorm)` | P2 | **PASS（诊断完成）** | `RAW` | **DEFER** | 真机 `rms.tsv` 实测 `fallback` 触发率仅 `5.18%` / `4.06%`（2 stage 合计 `fallback_max 2.18 ms`、`root_max 2.70 ms`、主 HVX `5.59 ms`），收益空间显著低于 SwiGLU（已实得 `-6.51 ms`），本轮不强改 RMSNorm |

---

## 3. R11 Agent Handoff 明细卡片（按 R10 §7 规范）

### 3.1 `R10-P1-01` & `R10-P1-03`：Host 未知状态修复、Mutation Test 与 `fixed.c` 生产客户端集成

- **ID / Severity / Status**：`R10-P1-01` (P1, **PASS** / **RETAIN**); `R10-P1-03` (P1, **PASS** 宿主集成 / 正式上层宿主与 SSR 仍待集成)
- **Changed files**：
  - `src/fixed/host/fixed_call.h`（`decoder_block_fixed_status_is_known_rejection` allowlist：仅允许 `ARGUMENT(1) / NONFINITE(2) / RESOURCE(3) / FORMAT(6)`，诊断编译时含 `DIAGNOSTIC_STOP(7)`；非 OK 严格校验 `backend==0 && workers==0 && length==expected`；新增 `decoder_block_fixed_client_state` 六态枚举及 `open/load/truncate/write_kv/read_kv/close_retry` 封装；`CLOSE_UNKNOWN` 状态下禁止二次 `release`）
  - `src/fixed/host/fixed.c`（全链路替换为 `struct decoder_block_fixed_client` 状态机）
  - `tests/fixed/integration/test_fixed_read_kv_call.c`（12 类畸形/未知状态用例 + `RELEASE_PENDING` / `CLOSE_UNKNOWN` 回归）
- **Failure & Mutation Tests（`REPLAY-HOST`）**：
  - `build/r11-phase1-20261220/r10_host_contract_probe.py`：
    - Clean：`mode=0..4` 全通过，`mode=2`（status `999`）返回 `rc=3 (UNKNOWN)`, `poison=1`, `subsequent_rc=4 (POISONED)`, `rpc_calls=1`, `output_unchanged=1`，`clean_exit=0`。
    - Mutation（`-DFIXED_CALL_MUTATION_SKIP_STATUS_ALLOWLIST`）：`mode=2` 退化为 `rc=2, poison=0, rpc_calls=2`，`mutation_exit=1`（成功捕获缺失守卫）。
  - `build/r11-phase1-20261220/test_fixed_read_kv_call_r11` → `FIXED_READ_KV_TRANSACTION PASS`。
  - `tests/fixed/integration/test_fixed_service.sh` → `PASS`（含 Hexagon v73 仿真器 `fixed block PASS`、`fixed softmax max HVX PASS`、`fixed next dump atomic 8/8 PASS`）。
- **Remaining limits**：Host 侧 `struct decoder_block_fixed_client` 为单所有者/外部串行契约；需在正式上层推理服务中绑定 owner 线程并补充真机 SSR/强杀恢复验证。

### 3.2 `R10-P1-02`：DMA 描述符、缓存、完成、错误静止态与多会话所有权契约

- **ID / Severity / Status**：`R10-P1-02` (P1, **PARTIAL** — 代码与宿主故障注入 **PASS**，SDK 侧无 user-mode `dmsyncht` 复位)
- **Changed files & source lines**：
  - `src/fixed/dsp/fixed_prefill_hmx.c`：
    - `enum fixed_hmx_dma_state { FIXED_HMX_DMA_IDLE, FIXED_HMX_DMA_INFLIGHT, FIXED_HMX_DMA_FAILED_UNDRAINED }`
    - `prepare()`：`op->tiles` 2048B 对齐，重排后一次性 `qurt_mem_cache_clean(..., QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE)`，失败即返回错误。
    - `fixed_prefill_hmx_create()`：64B 对齐堆描述符 `h->dma_desc`（128 B = 2 × 64 B，遵守 QCS8550 V73 unsigned PD 描述符必放 L2-cached DDR、禁放 VTCM 铁律）。
    - `dma_kick_weight_tile()` / `dma_wait_weight_tile()`：置 `INFLIGHT` → `Q6_dmstart_A` → `Q6_R_dmwait` 必须同时满足 `st == HEXAGON_UDMA_DM0_STATUS_IDLE && desc->dstate == HEXAGON_UDMA_DESC_DSTATE_COMPLETE` 方可转回 `IDLE`，否则永久置 `FAILED_UNDRAINED` 中毒。
    - `fixed_prefill_hmx_lock()` & `fixed_prefill_hmx_project_blocks_stream()`：非 `IDLE` 立即拒调；async `stream_fail` 先排空 `dma_inflight_slot` 并校验静止态。
    - `fixed_prefill_hmx_destroy()`：若处于 `INFLIGHT` 先 `Q6_R_dmwait` 检查是否 `IDLE`；**若最终为 `FAILED_UNDRAINED`，禁止调用 `HAP_compute_res_release`、`free(h->dma_desc)` 与 `free(h->op[i].tiles)`（隔离防 DMA UAF）**。
- **Multi-Session Ownership Contract**：DM0 为 per-hardware-thread 引擎；本路由通过 `HAP_compute_res_acquire`（HMX+VTCM 互斥）+ `service_fixed.c` `s->owner_thread` 绑定实现跨 session 串行隔离（R9 真机双 handle 压测已实证 `h2_concurrent_load=(0, 3=DECODER_BLOCK_RESOURCE)`，`h1` 关闭后 `h2` 正常接管）。
- **Fault Injection Test（`REPLAY-HOST`）**：`build/r11-phase1-20261220/test_dma_quiescence.py` → `DMA_ERROR_QUIESCENCE_FAULT_INJECTION PASS`（覆盖首/中/末 tile `ERROR`/`RUN`/`IDLE+INCOMPLETE` 错误隔离、中毒拒调、async HMX 失败正常排空与排空失败隔离）。
- **Remaining limits**：Hexagon SDK 6.6.0.0 unsigned PD 未导出 `qurt_user_dma_dmsyncht` 且 `Q6_R_dmsyncht` 为特权指令；若未来需在 DM0 错误后不重启 PD 即复用同一进程内资源，需 Qualcomm 签名 PD / SDK 官方复位接口。

### 3.3 第二阶段：`TURBO + DMA_SYNC`、`DMA_SYNC` 加固复测、`Activation Packing` 与 `SwiGLU VTCM LUT`（`RAW`）

#### 3.3.1 完整构建清单与栈审计（全入口 `qcs_decoder_block_skel_handle_invoke 8192` + `fixed_worker_main 4096`，均 `strict_rc=2` 因未知外部符号 `vsnprintf/floor`）

| Build Name | `skel_sha256` (前 12 位) | `build-identity.txt` SHA (前 12 位) | 额外 VTCM | 主栈小计 (B) | Worker 栈小计 (B) |
|---|---|---|---:|---:|---:|
| `r11-max-copy4` | `6eb0fa98dc16` | `04f8a659a0da` | `0 B` | `5960 / 8192` | `3240 / 4096` |
| `r11-max-dma-sync` | `38b9f0797539` | `16cc3d57ec42` | `0 B` | `5960 / 8192` | `3240 / 4096` |
| `r11-turbo-copy4` | `7c71ac7f1c83` | `c1cc735bb45c` | `0 B` | `5960 / 8192` | `3240 / 4096` |
| `r11-turbo-dma-sync` | `700c8a662574` | `235136202fb3` | `0 B` | `5960 / 8192` | `3240 / 4096` |
| `r11-max-dma-sync-actpar` | `005b75f5e16f` | `b595bd07cafa` | `0 B` | **`5832 / 8192`** | `3240 / 4096` |
| `r11-max-dma-sync-swiglu-vtcm` | `31328b12533d` | `9ee63c2b23fe` | `+131,584 B` (`128.5 KiB`) | `5960 / 8192` | `3320 / 4096` |
| `r11-max-dma-sync-actpar-swiglu-vtcm` | `5bb49ff06436` | `f209fe9d956b` | `+131,584 B` (`128.5 KiB`) | **`5832 / 8192`** | `3320 / 4096` |

（完整 64 位 SHA-256 见 `build/r11-phase2-20261220/builds-manifest.json` 与 `swiglu-vtcm-manifest.json`。）

#### 3.3.2 真机 2x ABBA 端到端结果（排除 `rep0`，`n=20/arm`，nearest-rank `p95`，同次 rep 配对求和，`288/288` 全字节 EXACT vs CPU Oracle）

| 实验（Arm A vs Arm B） | 工作点 | A T512 P50 (p95) | B T512 P50 (p95 / max) | T512 Delta (`B<A`) | 配对 `T512+T1` P50 | Post-prefill T1 P50 | 数值校验 | 决定 |
|---|---|---:|---:|---:|---:|---:|---|---|
| `turbo-copy4-vs-dma-sync` | **TURBO** | `91.170` (`92.312`) | **`79.382`** (`81.877 / 82.162`) | **`-11.788 ms (-12.93%)`** (`400/400`) | `98.423 → 86.644 ms` | `7.246 → 7.141 ms` | `288/288` EXACT | **RETAIN（独立 TURBO 基线）** |
| `max-copy4-vs-dma-sync` | **MAX** | `80.813` (`81.531`) | **`71.527`** (`72.607 / 72.735`) | **`-9.285 ms (-11.49%)`** (`400/400`) | `87.235 → 78.148 ms` | `6.458 → 6.535 ms` | `288/288` EXACT | **RETAIN（确认 P1 加固零退化）** |
| `max-dma-sync-vs-actpar` | **MAX** | `71.309` (`72.092`) | **`68.440`** (`69.490 / 69.826`) | **`-2.870 ms (-4.02%)`** (`396/400`) | `77.743 → 75.061 ms` | `6.438 → 6.519 ms` | `288/288` EXACT | **RETAIN（opt-in 候选，破 70 ms）** |
| `dma-sync-vs-swiglu-vtcm` | **MAX** | `71.157` (`71.826`) | **`64.644`** (`65.708 / 66.272`) | **`-6.513 ms (-9.15%)`** (`400/400`) | `77.489 → 71.277 ms` | `6.289 → 6.710 ms` | `288/288` EXACT | **RETAIN（单因子 opt-in，破 65 ms）** |
| `actpar-vs-actpar-swiglu-vtcm` | **MAX** | `68.758` (`69.644`) | **`62.082`** (`63.614 / 64.137`) | **`-6.676 ms (-9.71%)`** (`400/400`) | **`75.198 → 68.631 ms`** | `6.454 → 6.482 ms` | `288/288` EXACT | **RETAIN（组合探索候选，连配对均破 70 ms）** |

- **SwiGLU Profile 实测归因（`build/r11-phase2-20261220/diag-swiglu-vtcm-profile.json`）**：`SWIGLU` 阶段 p50 从 `11.828 ms` 降至 **`5.228 ms`（`-6.600 ms`，`2.26×`）**，`PROJECT` 维持 `13.344 ms`（`288/288` EXACT）。

#### 3.3.3 连续 `short` / `long` Decode 实测（`r11-max-dma-sync` vs `r11-max-dma-sync-actpar`，`build/r11-phase2-20261220/decode-max-dma-sync-vs-actpar.json`，`144/144` EXACT）

| 场景 | 指标 | `r11-max-dma-sync` (A) | `r11-max-dma-sync-actpar` (B) | Delta |
|---|---|---:|---:|---:|
| **`short` (`L=0..511`, 10 seq/arm)** | per-token p50 (`p95 / p99`) | `6.1533` (`7.078 / 8.422`) | **`6.1422`** (`7.028 / 8.694`) | `-0.0111 ms`（零退化） |
| | per-sequence sum p50 (`p95`) | `3182.35` (`3199.07`) | **`3170.19`** (`3224.51`) | `-12.16 ms` |
| | per-sequence span p50 | `3218.23` | **`3202.90`** | `-15.32 ms` |
| **`long` (`L=3968..4095`, 10 seq/arm)** | per-token p50 (`p95 / p99`) | `19.3161` (`20.108 / 20.504`) | `19.5571` (`20.192 / 20.576`) | `+0.2410 ms (+1.25%)` |
| | per-sequence sum p50 (`p95`) | `2434.32` (`2510.72`) | `2479.39` (`2520.50`) | `+45.07 ms (+1.85%)` |
| | per-sequence span p50 | `2447.74` | `2501.34` | `+53.60 ms` |

> **诚实边界**：`PROJ_ACT_PARALLEL` 与 `SWIGLU_VTCM_LUT` 均不参与 `run_one` T1 Decode 执行，但二进制布局与总线噪声仍可能在 `long` 序列上呈现 `~1–2%` 波动；`SWIGLU_VTCM_LUT` 的独立 `short/long` Decode 与持续热稳态尚未单测，待下一轮补齐后再评估晋级。

---

## 4. 全量门禁与未关闭项

- **已验证 PASS 门禁（`build/r11-phase1-20261220/run_r11_final_gates.py`）**：
  - 动态路线零改动隔离（`dynamic-isolation-r11.json`：`114/114` 函数、`9/9` ALLOC 段完全一致）
  - `tools/common/check_repository.py` (`PASS`)
  - Python 合约与单测（`test_build_contract` 含 DMA 与 `SWIGLU_VTCM_LUT` 互斥合约、`test_repository_layout`、`test_stack_audit`、`test_verify_bundle`、`test_fixed_tsan_entry`、`rpc_lifecycle.test_probe`）
  - `r10_host_contract_probe.py`（clean `exit=0` + Mutation `exit=1`）
  - `test_dma_quiescence.py`（`DMA_ERROR_QUIESCENCE_FAULT_INJECTION PASS` + `38.9375 MiB / 1176` 描述符核对）
  - `test_fixed_read_kv_call_r11`、`test_fixed_lifecycle.sh`、`test_fixed_service.sh`（含 Hexagon v73 仿真器）、`test_fixed_prefill.sh`、`test_fixed_qk_pipeline.sh`、`test_fixed_tsan.sh`
- **仍为 `BLOCKED` / 未验证项（禁止绕过或伪造 PASS）**：
  1. `R10-P1-04`（正式精度）：仓库仍无真实 17 节点 QNN HTP tensor dump，也无维护者授权的正式发布提交。
  2. `R10-P1-04`（运行时栈）：QuRT v73 头文件无用户态栈高水位查询 API，`stack_audit.py --strict` 仍退出 `2`（`vsnprintf/floor` 等外部符号预算未知）。
  3. `R10-P1-04`（独立功耗与长时热验收）：USB 连接下 `battery/power_now` 静态无独立 CDSP 动态功耗，且缺少 10–30 分钟产品热验收线。
  4. `SWIGLU_VTCM_LUT` 与 `DMA_SYNC+ACT_PARALLEL+SWIGLU_VTCM_LUT`：待补齐独立 `short/long` 连续 Decode 与 `MAX`/`TURBO` 持续热稳态验证。
