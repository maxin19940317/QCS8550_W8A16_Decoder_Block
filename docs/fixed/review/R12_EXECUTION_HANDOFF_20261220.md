# SM8550 W8A16 Decoder Block — R12 Agent Handoff（2026-12-20 修订版）

> **审查范围**：`qnn_aligned_fixed_a16_v1` 路线（QCS8550 / SM8550 `kalama`, `soc_id=603`, Hexagon v73, SDK `6.6.0.0`, Tools `19.0.07`）单个量化 decoder block（short/long KV decode 与 T512 prefill，不声称完整模型 token 吞吐）。  
> **状态分类与证据契约**：严格区分验收状态（`PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`）、证据类型（`STATIC / DERIVED / MODEL / RAW / REPLAY / REPORTED`）与实验决定（`RETAIN / REJECT / DEFER`）。  
> **修订说明**：本修订版根据 R12 Code Review 两轮反馈完成四项纠正：（1）补跑单一规范三场景正式 `tools/common/summarize.py`（消除此前参数错误 `exit=2` 的无效日志），完整归档并逐项汇报 `verdict.tsv`；（2）将 DMA 析构/故障隔离修复与 VTCM Gather 性能收益严格分别定级；（3）修复 `fixed_prefill_hmx_destroy` 与 `fixed_prefill_hmx_unlock` 中 `HAP_compute_res_hmx_unlock` / `HAP_compute_res_release` / `power(h, 0)` 忽略返回码并在 HMX power-off 失败后仍释放 Owner `h` 的独立清理状态缺陷，补充 7 用例真实源码抽取回放与重试测试；（4）按原始 `start_ns` 与遥测时间戳重算 15s 分窗、温升斜率与采样间隔，**撤除“热稳态”与“1 Hz 热监控”标签**（`MAX Decode` 仅 5 个样本、最大间隔 `48.89s`，明确标为 `FAIL / INCOMPLETE`）。  
> **生产晋级声明**：`R11-P1-04` 仍为 `BLOCKED`，**本轮未晋级任何生产默认路径或放松任何构建/数值/栈门禁**。

---

## 1. 冻结基线与历史否决清单（不可变）

| 基线 / 路线 | 工作点 | T512 P50（ms） | 状态 | 备注 |
|---|---|---:|---|---|
| **R11 冻结工程基线（MAX）** | `MAX/MASK + DMA_SYNC + ACT_PARALLEL` | `68.974505` | 冻结基线 | R11 评审冻结，不可改写 |
| **R11 冻结工程基线（TURBO）** | `TURBO/MASK + DMA_SYNC` | `79.822187` | 冻结基线 | R11 评审冻结，不可改写 |
| **R10 回退基线** | `MAX/MASK + DMA_SYNC` | `71.461224` | 回退基线 | 保留回退 |
| **R9 回退基线** | `MAX/MASK + COPY4` | `80.870521` | 回退基线 | 保留回退 |

**已证伪并保持 `REJECT` 的路线（本轮未重复实施）**：
- `DMA_ASYNC`（双缓冲异步权重 DMA，R9/R10 实测劣化）
- `EXACT_ROOT_ONCE`（R8 实测劣化）
- `LUT8`、`GROUP8`、`CHUNK512`、`COPY8`、单线程 `PROJ_TILE_FUSE`

---

## 2. R12 第一阶段：正确性阻塞项闭环与分别定级

### 2.1 修改文件清单（全部最小范围、可回退）

| 文件 | 变更内容 | 对应阻塞项 |
|---|---|---|
| `src/common/decoder_block.h` | 新增 `DECODER_BLOCK_ENGINE_FAULT = 8`，显式区分「KV 未提交」与「底层硬件/DMA 引擎已故障」 | `R11-P1-02` |
| `src/fixed/host/fixed_call.h` | 新增 `DECODER_BLOCK_FIXED_CALL_ENGINE_FAULT = 5`；保留 R10-P1-01 白名单（`ARGUMENT/NONFINITE/RESOURCE/FORMAT`）与变异钩子 `-DFIXED_CALL_MUTATION_SKIP_STATUS_ALLOWLIST`；`decoder_block_fixed_client_batch_call` 对 `UNKNOWN` 与 `ENGINE_FAULT` 均自动置位 `poisoned = 1` 并本地拦截后续计算 | `R11-P1-02` / `R10-P1-01` |
| `src/fixed/dsp/fixed_prefill_hmx.h` & `.c` | 新增 `fixed_prefill_hmx_faulted()` 与 `fixed_prefill_hmx_prepare_destroy()`；将 `fixed_prefill_hmx_destroy()` 改为 `int`，在 DMA 非静默、**或 `HAP_compute_res_hmx_unlock` / `HAP_compute_res_release` / `power(h, 0)` 任一失败时均立即返回 `-1`、保留对应状态位且绝不释放 `h`**（`fixed_prefill_hmx_unlock` 亦仅在解锁成功时清零 `h->locked`）；支持无重复解锁/无重复释放的幂等重试；入口检查 `dma_state != IDLE` | `R11-P1-01` / `R11-P1-02` / R12-CR 清理缺陷 |
| `src/fixed/dsp/fixed_prefill.h` & `.c` | 新增 `fixed_prefill_faulted()`；`fixed_prefill_busy()` 纳入 `fixed_prefill_hmx_prepare_destroy(p->hmx) != 0`；`fixed_prefill_destroy()` 先预检 `projector` 与 `hmx` 再释放并在成功后置空指针防二次释放；`fixed_prefill_run()` 入口拦截故障引擎返回 `DECODER_BLOCK_ENGINE_FAULT`；`project()` 在 `fixed_pool_bg_begin` 失败时调用 `fixed_prefill_hmx_projection_end()` 清除一次性预打包 token | `R11-P1-01` / `R11-P1-02` / `R11-P2-02` |
| `src/fixed/dsp/fixed_block.c` | 在 `run_one()`（T1）与 `fixed_block_run()`（T512）入口均检查 `fixed_prefill_faulted(b->prefill)`，在触碰工作区前拒绝并返回 `DECODER_BLOCK_ENGINE_FAULT` | `R11-P1-02` |
| `src/fixed/dsp/fixed_project.c` | 检查 `fixed_prefill_hmx_destroy(p->hmx)` 返回值并在成功后置空 `p->hmx` | `R11-P1-01` |
| `src/fixed/rpc/service_fixed.c` | 保持严格逆序释放契约（`fixed_block_busy` 预检通过后才 `performance_vote_end` 再 `fixed_block_destroy`，事件序 `BVrdb`）；当 DMA `FAILED_UNDRAINED` 时 `fixed_block_busy` 返回 1，直接返回 `AEE_EITEMBUSY`，保持 power vote、`s->block` 与 `h` 在 `RELEASE_PENDING` 下完整可达 | `R11-P1-01` |
| `tests/fixed/unit/test_fixed_prefill_destroy.c` & `tests/fixed/integration/test_fixed_read_kv_call.c` | 新增 `hmx_undrained` 析构预检重试用例与 `DECODER_BLOCK_ENGINE_FAULT` 非提交 + 自动 `POISONED` 回归测试 | `R11-P1-01` / `R11-P1-02` |

### 2.2 第一阶段实测命令与结果（全部本轮重跑）

| 阻塞项 / 门禁 | 实际执行命令 | 结果 | 证据类型 | 产物路径 |
|---|---|---|---|---|
| `R11-P1-01` 真实析构函数抽取回放（含 HMX power-off / release / unlock 失败重试）+ 释放变异 | `python3 build/r12-phase1-20261220/test_r11_p1_01_02.py` | **PASS**（clean 7/7 用例全通：含 DMA 未静默、HMX power-off 失败、compute_res_release 失败、hmx_unlock 失败及幂等重试；mutation `FREE_UNDRAINED_OWNER` 命中 `exit=168`） | `REPLAY` | `build/r12-phase1-20261220/test_r11_p1_01_02.py` |
| `R11-P1-03` 真实 Hexagon v73 HVX128B 打包差分 + 哨兵 + 双变异 | `python3 build/r12-phase1-20261220/test_actpar_v73.py`（`hexagon-clang -mcpu=hexagonv73 -mhvx -mhvx-length=128B` + `hexagon-sim --mv73`） | **PASS**（`18/18` 用例跨 `K=896/4864`、`rows={1,3,4,16,32,48,63,64,256}`、`0xA5` 哨兵零越界；`mut_missing_worker` 与 `mut_swap_planes` 均命中 `MISMATCH`） | `RAW`（v73 ISA 仿真） | `build/r12-phase1-20261220/test_actpar_v73.py` |
| `R10-P1-01` 未知业务状态回归 + 变异 | `python3 build/r11-phase1-20261220/r10_host_contract_probe.py` | **PASS**（clean `exit=0`; mutation `SKIP_STATUS_ALLOWLIST` `exit=1`） | `REPLAY` | `build/r11-phase1-20261220/r10_host_contract_probe.py` |
| Prefill 单元 + 析构预检 + 管线变异 | `bash tests/fixed/unit/test_fixed_prefill.sh` | **PASS**（全部 `FIXED_PREFILL_UNIT PASS` + 管线变异 `PASS`） | `RAW` | `tests/fixed/unit/test_fixed_prefill.sh` |
| 生命周期 ASan/LSan/UBSan（4 变体） | `bash tests/fixed/integration/test_fixed_lifecycle.sh` | **PASS**（`BURST / TURBO / OWNER / PROFILE` 4/4 `FIXED_LIFECYCLE PASS`，`BVrdb` 逆序契约通过） | `RAW` | `build/fixed-lifecycle.2F1ZVU` |
| 服务集成 + `ENGINE_FAULT` + v73 仿真 | `bash tests/fixed/integration/test_fixed_service.sh` | **PASS**（含 `FIXED_READ_KV_TRANSACTION PASS`、`fixed call guard: PASS`、`hexagon-sim v73na_1`） | `RAW` | `build/test-fixed-service.i0DrGX` |
| Host TSan 完整并发套件 | `bash tests/fixed/integration/test_fixed_tsan.sh` | **PASS**（`FIXED_HOST_TSAN PASS`，`health / pipeline-128/256/512 / lifecycle-5 variants` 0 race） | `RAW`（Host only; HMX/HAP test doubles） | `build/fixed-tsan.gGcuR0` |
| 动态路径零回归隔离 | `python3 build/r12-phase1-20261220/run_r12_final_gates.py` | **PASS**（`114/114` 函数反汇编逐指令一致、`9/9` ALLOC 段一致、`skel_sha256=f335efeef0e6...`） | `RAW` | `build/r12-phase1-20261220/dynamic-isolation-r12.json` |
| 仓库规范 + 6 个 Python 单测 + QK 管线 | `run_r12_final_gates.py` | **PASS**（`check_repository.py`、`test_build_contract`、`test_repository_layout`、`test_stack_audit`、`test_verify_bundle`、`test_fixed_tsan_entry`、`rpc_lifecycle.test_probe`、`test_fixed_qk_pipeline.sh` 全通） | `RAW` | `build/r12-phase1-20261220/gate-*.log` |

### 2.3 R12 两类成果的严格分别定级（正确性修复 vs 性能候选）

| 成果类别 | 具体范围 | 证据类型 | 验收状态 | 实验决定 | 边界与未闭环项 |
|---|---|---|---|---|---|
| **A. DMA 析构所有权与故障隔离修复** | `R11-P1-01`（非静默不释放 `h` 与 vote）、`R11-P1-02`（`ENGINE_FAULT` 强分离与自动 `POISONED`）、`R11-P1-03`（v73 HVX128B 差分与双变异）、`R11-P2-02`（`bg_begin` 清理预打包 token） | `REPLAY`（源码抽取回放+变异）+ `RAW`（Host ASan/UBSan/TSan + v73 ISA 仿真） | **PASS**（宿主与仿真层）；物理芯片 DM0 硬件挂起故障注入为 **`UNVERIFIED`** | **RETAIN**（已落入候选源码，待 `R11-P1-04` 闭环后随生产发布） | 未在真机人为挂死物理 DM0 硬件（属破坏性操作） |
| **B. VTCM Gather 性能收益（`SWIGLU_VTCM_LUT`）** | 128 KiB `silu` LUT 驻留 VTCM + `Q6_vgather_ARMWw` + `Q6_Vh_vdeal_Vh`（保持独立 Scalar Oracle 与冷路径回退） | `RAW`（QCS8550 真机同工作点 2×ABBA + 连续 Decode + `summarize.py` 正式数值校验） | 数值与性能收益 **`PASS`**（`288/288` EXACT vs CPU Oracle，`summarize.py` `short/long` 6/6 数值门禁 + 2/2 重复性门禁 `PASS`）；生产发布门禁 **`BLOCKED`**（`R11-P1-04`） | **RETAIN（仅实验候选，不晋级生产默认）** | `summarize.py` `build=FAIL` / `bundle=FAIL` / `acceptance=FAIL`；`stack_audit --require-external-budgets` `rc=2`；60s 负载非热稳态 |

---

## 3. R12 第二阶段：构建身份、正式门禁与真机实测（QCS8550）

### 3.1 构建身份与栈审计（全部来自同一 R12 硬化源码快照）

| 构建变体 | `libqcs_decoder_block_skel.so` SHA-256（前 16 位） | FastRPC 入口静态栈（上限 8192 B） | Worker 入口静态栈（上限 4096 B） | `--require-external-budgets` |
|---|---|---|---|---|
| `r12-turbo-dma-sync` | `ca3962a742f044b9` | `5960 B`（`av_backend -> hexkl -> _HAP_debug_v2 -> vsnprintf`） | `3240 B`（`rope_rows -> floor`） | `rc=2`（外部符号未知） |
| `r12-turbo-dma-sync-actpar` | `87d14fd93d5f5d37` | `5832 B`（`qk_backend -> hexkl -> _HAP_debug_v2 -> vsnprintf`） | `3240 B` | `rc=2` |
| `r12-turbo-dma-sync-actpar-swiglu-vtcm` | `694ba0032bad3ec9` | `5840 B` | `3320 B`（`swiglu_hvx_impl -> floor`） | `rc=2` |
| `r12-max-dma-sync-actpar` | `c5275554d2c7cffb` | `5832 B` | `3240 B` | `rc=2` |
| `r12-max-dma-sync-actpar-swiglu-vtcm` | `d08013ccfdd4bffa` | `5840 B` | `3320 B` | `rc=2` |
| `r12-diag-actpar-swiglu-vtcm`（profile/diag） | `b28848a3cefc682e` | `7408 B` | `3576 B` | `rc=2` |

> 完整 64 位 SHA-256 与调用链归档于 `build/r12-phase2-20261220/builds-manifest.json`。`SWIGLU_VTCM_LUT` 新增 VTCM 占用 `131,584 B`（128 KiB LUT + `4×128 B` worker scratch，总占用远低于 8 MiB）。

### 3.2 同工作点独立 2×ABBA 真机对照（Prefill T512 + Paired T1，`n=20/arm`，全部 `288/288` EXACT vs CPU Oracle）

| 实验（严格同工作点） | Arm A（P50 / P95 / P99, ms） | Arm B（P50 / P95 / P99, ms） | T512 ΔP50（ms / %） | Mann-Whitney `B < A` | Paired T512+T1 P50（ms） | 数值一致性 | 实验决定 |
|---|---|---|---|---:|---|---|---|
| **Exp 1**：`TURBO + DMA_SYNC` vs `+ ACT_PARALLEL` | `79.356 / 80.932 / 81.768` | `77.008 / 78.469 / 78.817` | **`-2.349`（`-2.96%`）** | `380/400` | `86.454 -> 84.252` | `288/288` EXACT | **RETAIN（候选）** |
| **Exp 2a**：`TURBO + ACT_PARALLEL` vs `+ SWIGLU_VTCM_LUT` | `76.139 / 78.861 / 79.382` | **`69.776 / 71.294 / 71.668`** | **`-6.363`（`-8.36%`）** | **`400/400`** | `83.175 -> 77.030` | `288/288` EXACT | **RETAIN（候选）** |
| **Exp 2b**：`MAX + ACT_PARALLEL` vs `+ SWIGLU_VTCM_LUT` | `69.132 / 69.658 / 69.662` | **`62.107 / 62.802 / 63.180`** | **`-7.024`（`-10.16%`）** | **`400/400`** | `75.469 -> 68.623` | `288/288` EXACT | **RETAIN（候选）** |

### 3.3 连续 Short / Long Decode 对照（`MAX` 最终候选 ABBA，`144/144` EXACT）

对比 `r12-max-dma-sync-actpar`（A）vs `r12-max-dma-sync-actpar-swiglu-vtcm`（B），来源：`build/r12-phase2-20261220/decode-max-actpar-vs-swiglu-vtcm.json`：

| 场景 | 指标 | Arm A（ms） | Arm B（ms） | ΔP50（ms） | 一致性 |
|---|---|---:|---:|---:|---|
| **Short**（`L=0..511`, `n=5120` tok / `10` seq） | Per-token P50 / P95 / P99 | `6.1595 / 6.9905 / 8.1446` | `6.1547 / 7.0430 / 8.4235` | `-0.0048` | `72/72` EXACT |
| Short | Per-sequence sum / span P50 | `3169.79 / 3206.38` | `3179.32 / 3211.41` | `+9.54 / +5.03` | — |
| Short | 分位点 P50（`L=0/63/64/255/511`） | `5.006 / 5.639 / 5.634 / 6.223 / 6.965` | `5.145 / 5.611 / 5.604 / 6.279 / 7.007` | 噪声内持平 | — |
| **Long**（`L=3968..4095`, `n=1280` tok / `10` seq） | Per-token P50 / P95 / P99 | `17.8640 / 20.0445 / 20.3940` | `17.2074 / 19.2877 / 19.9394` | `-0.6566` | `72/72` EXACT |
| Long | Per-sequence sum / span P50 | `2337.67 / 2351.19` | `2210.31 / 2219.01` | `-127.36 / -132.19` | — |
| Long | 分位点 P50（`L=3968/4031/4095`） | `17.412 / 18.731 / 18.727` | `17.034 / 17.281 / 17.330` | `-0.38 ~ -1.45` | — |

> 注：Decode 路径不调用 `fixed_prefill` 的 SwiGLU，short/long Decode 无任何功能或性能回退（long 的改善归因于单次会话缓存/温态波动，不声称 Decode 加速）。

### 3.4 正式 `summarize.py` 门禁实测结果（`RAW`，已修正初版参数错误 `exit=2`）

执行命令（`build/r12-phase2-20261220/run_formal_summarize.sh`）：
```bash
python3 tools/common/run_device.py --transport 1 \
  --build build/r12-phase2-20261220/r12-max-dma-sync-actpar-swiglu-vtcm \
  --inputs build/r8-phase1-20261220/inputs --fixed-inputs build/r8-phase1-20261220/fixed-inputs \
  --output build/r12-phase2-20261220/formal-run-r12-max-cand --mode formal --scenes short long prefill
python3 tools/common/summarize.py \
  build/r12-phase2-20261220/formal-run-r12-max-cand \
  artifacts/qnn-evidence/qnn-0.3c-formal-d2.tar.gz \
  build/r12-phase2-20261220/formal-summary-r12-max-cand
```
退出码：`exit_code=1`（来源：`build/r12-phase2-20261220/formal-summarize-r12-max-cand.log` 与 `formal-summary-r12-max-cand/verdict.tsv`）：

| 门禁项 | 状态 | 实测观测值 | 门禁阈值 / 说明 |
|---|---|---|---|
| `build` | **FAIL** | `build flags differ from the route` | 候选宏未晋级默认路线（按设计拦截） |
| `collection` | **PASS** | `mode=formal` | `mode=formal` |
| `bundle` | **FAIL** | `invalid completed.txt` | `run_device --scenes short long prefill` 超出 `qnn-0.3c-formal-d2` 默认两场景列表 |
| `device` | **PASS** | `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys` | — |
| `inputs` | **PASS** | `manifest` | SHA-256 匹配 `artifacts/manifest.sha256` |
| `environment` | **PASS** | `recorded, not judged` | — |
| `numeric.short.hidden_out` | **PASS** | `rel_l2=0.00497226`, `median=0.000470331`, `max_abs=0.0138912` | `<=0.01 / <=0.001 / <=0.03` |
| `numeric.short.k_out` | **PASS** | `rel_l2=0.000130202`, `median=8.4009e-05`, `max_abs=0.00083907` | `<=0.0005 / <=0.002` |
| `numeric.short.v_out` | **PASS** | `rel_l2=0.000217757`, `median=7.88399e-05`, `max_abs=0.000407807` | `<=0.0005 / <=0.002` |
| `repeat.short` | **PASS** | `reps=6` | `identical bytes` |
| `numeric.long.hidden_out` | **PASS** | `rel_l2=0.00153943`, `median=0.000429486`, `max_abs=0.0044474` | `<=0.01 / <=0.001 / <=0.03` |
| `numeric.long.k_out` | **PASS** | `rel_l2=9.08274e-05`, `median=5.28446e-05`, `max_abs=0.000960928` | `<=0.0005 / <=0.002` |
| `numeric.long.v_out` | **PASS** | `rel_l2=0.000195677`, `median=5.31943e-05`, `max_abs=0.000340762` | `<=0.0005 / <=0.002` |
| `repeat.long` | **PASS** | `reps=6` | `identical bytes` |
| `acceptance` | **FAIL** | `contract_sha256=466953d8e62b7627dbc4b8940d5afc2cfbf86d7a420835027ffc0261936294bb` | 因 `build` 与 `bundle` 为 `FAIL`，正式验收不通过 |
| `target.short / long / prefill` | `TARGET_PENDING` | `short=3164.304 ms`, `long=2197.827 ms`, `prefill=none` | `qnn-0.3c-formal-d2` 仅含 short/long；Prefill 精确性由 CPU Oracle `288/288` 独立验证 |

### 3.5 60s 短窗连续零间隙持续负载（按原始 `start_ns` 分窗重算；**非热稳态**）

> **定性修正**：以下数据来自每工作点 60s 连续 Prefill+Next + 60s 连续 Decode（`sustained_runner` + 主机 `adb shell` 热遥测轮询 + `sysMonApp`），原始脚本 `build/r12-phase2-20261220/recompute_sustained_windows.py` 与完整分窗数据 `r12-sustained-windowed-recompute.json`。实测发现两项硬边界：（1）60s Prefill 窗口内 `NSP` 温度仍在以 `+4.04 ~ +5.24°C/min` 爬升（后半程仍上升 `+1.5°C`），且 `TURBO` Decode 出现 `Charging -> Not charging` 状态切换，**非热稳态**；（2）受 `adb shell` 轮询耗时影响，Prefill 与 `TURBO` Decode 实际有效热采样间隔为 **`3.3–3.7s`（~0.3 Hz）**，而 **`MAX` Decode 仅采到 `5` 个样本、最大采样间隔达 `48.89s`（`gaps=[7.22, 3.40, 3.26, 48.89]s`），`MAX` Decode 完整 1 Hz 热监控验收为 `FAIL / INCOMPLETE`**。因此本组数据仅证明 60s 短窗高占空比（97.8%–99.7%）RPC 稳定性，**多分钟热平衡与设备端连续 1 Hz 热监控均为 `UNVERIFIED` / `INCOMPLETE`**。

#### （1）Prefill+Next 60s 短窗按原始 `start_ns` 15s 分段

| 工作点候选 | `[0s,15s)` P50 / P99 (n) | `[15s,30s)` P50 / P99 (n) | `[30s,45s)` P50 / P99 (n) | `[45s,65s)` P50 / P99 (n) | 全窗 P50 / P99 / Max (n) | 温度与斜率（`NSP`） | `sysMonApp` 实际频率 / AXI（Mean / Max） |
|---|---|---|---|---|---|---|---|
| **`MAX` 候选** (`d08013cc`) | `60.716 / 64.908` (216) | `61.107 / 65.449` (214) | `60.676 / 64.844` (216) | `60.762 / 65.064` (215) | `60.773 / 65.096 / 66.403` (861, duty `97.79%`) | `35.2 -> 41.2 -> 46.3°C` (`max 47.9°C`, **斜率 `+5.24°C/min`**, 后半程 `+1.5°C`, `Charging`, 热限频 `0.0 MHz`) | Q6 `1418.4 / 1478.4 MHz`, BIMC `3993.9 / 4237.3 MHz`, AXI RD `938.4 / 6913.1`, WR `861.6 / 5654.3 MB/s` |
| **`TURBO` 候选** (`694ba003`) | `67.435 / 74.294` (194) | `67.857 / 74.251` (193) | `67.508 / 74.449` (194) | `67.780 / 75.051` (194) | `67.611 / 74.291 / 75.909` (775, duty `97.99%`) | `36.4 -> 41.2 -> 45.1°C` (`max 45.9°C`, **斜率 `+4.04°C/min`**, 后半程 `+1.5°C`, `Charging`, 热限频 `0.0 MHz`) | Q6 `1346.8 / 1478.4 MHz`, BIMC `3002.6 / 4237.3 MHz`, AXI RD `850.2 / 5644.1`, WR `771.9 / 5233.6 MB/s` |

#### （2）Decode 60s 短窗按原始 `start_ns` 15s 分段（512-tok 连续循环）

| 工作点候选 | `[0s,15s)` P50 / P99 (n) | `[15s,30s)` P50 / P99 (n) | `[30s,45s)` P50 / P99 (n) | `[45s,70s)` P50 / P99 (n) | 全窗 P50 / P99 (n) | 温度与供电观测 |
|---|---|---|---|---|---|---|
| **`MAX` 候选** | `5.883 / 8.307` (2006) | `6.153 / 8.415` (2418) | `6.150 / 8.265` (2423) | `6.140 / 7.872` (2881) | `6.101 / 8.289` (9728, duty `99.63%`, `exact=1`) | `39.2 -> 42.8 -> 40.0°C` (`max 43.6°C`, **仅 `n=5` 样本、`max_gap=48.89s`，1 Hz 热监控 `FAIL / INCOMPLETE`**) |
| **`TURBO` 候选** | `6.069 / 8.283` (1859) | `6.265 / 8.962` (2328) | `6.365 / 8.830` (2338) | `6.466 / 9.359` (2691) | `6.316 / 8.956` (9216, duty `99.68%`, `exact=1`) | `39.6 -> 40.4 -> 40.8°C` (`max 42.8°C`, `n=19`, `max_gap=3.60s` 约 0.3 Hz；**出现 `Charging -> Not charging` 切换与 `+0.397 ms` 爬升**) |

---

## 4. 热点归因专项（SwiGLU / RMSNorm / Attention，为 R13 路线图提供实证）

来源：`build/r12-phase2-20261220/diag-actpar-swiglu-vtcm-summary.json`（`r12-diag-actpar-swiglu-vtcm`，ticks / 19200 = ms，严格区分顶层段与子段，不重复相加嵌套字段）：

| 热点段 | R11 诊断耗时（ms） | R12 候选耗时（ms） | 归因分析与 R13 探索方向（保持精确 Oracle） |
|---|---:|---:|---|
| **SwiGLU** | `11.828` | **`5.266`**（`-6.562 ms`, `2.25×`） | `lookup_max` 由 `0.1355 ms -> 0.0059 ms`（`23×` 提速）；剩余结构：向量算术 ~67%（`0.0641 ms`）、冷回退 ~27%（`0.0253 ms`, `98/608` blocks）、查表仅 ~6% |
| **RMSNorm (`PREP`)** | `10.097` | `10.881`（2 stages 含诊断插桩） | Stage 0/1 `whole_rows=0`，`fallback_lanes` 分别 `23777 (5.18%)` / `18635 (4.06%)`，`root_max` 合计 `2.699 ms`，`fallback_max` 合计 `2.197 ms`，主 HVX 约 `5.76 ms`（严禁重复 `EXACT_ROOT_ONCE`） |
| **Projection (`PROJECT`)** | `14.12`（DMA_SYNC） | `10.975`（DMA_SYNC + ACTPAR） | 7 个矩阵投影已压至 ~11 ms；剩余瓶颈为 HMX microkernel、readback 与 epilogue |
| **QK (`QK_WORK`)** | — | `7.146` | Attention 内最大单段；R13 可检查 QK 打包/epilogue 数据流与流水线重叠 |
| **Softmax (`SOFTMAX_WORK`)** | `6.460` | `6.396` | 精确 exp 查表与数据搬运；R13 可评估 VTCM 驻留 Softmax exp LUT（须先验证 VTCM 生命周期与精确一致性） |
| **Bias + RoPE (`BIAS_ROPE`)** | — | `5.946` | 需核实与 `QKV_BIAS_WORK` 嵌套口径；R13 可评估 RoPE LUT/向量融合 |
| **AV (`AV_WORK`)** | — | `3.815` | 子段拆解：`AV_REQUANT_WORK = 2.472 ms`（65%）、`AV_PACK_WORK = 0.836 ms`（22%）、`AV_READBACK_WORK = 0.112 ms`、`AV_HMX_WORK = 0.073 ms` |
| **Commit (`COMMIT`)** | `2.785` | `2.703` | 保留失败原子性的 KV 转换与提交拷贝 |

---

## 5. 限制与未验证事项（诚实边界）

1. **未晋级生产默认路径（`R11-P1-04`: `BLOCKED`）**：`summarize.py` 返回 `exit=1`（`build=FAIL`、`bundle=FAIL`、`acceptance=FAIL`），所有实验宏均需显式启用，未修改生产默认宏或放松验收阈值。
2. **外部函数栈上限（`UNVERIFIED`）**：`stack_audit.py --require-external-budgets` 对所有构建返回 `rc=2`（外部库符号 `vsnprintf` 与 `floor` 栈帧未知），当前可证静态栈为 `5840 B / 8192 B`（FastRPC 入口）与 `3320 B / 4096 B`（worker 入口）。
3. **物理芯片 DM0 硬件挂起故障注入（`UNVERIFIED`）**：`R11-P1-01` 已通过真实源码抽取回放 + 变异测试 + 生命周期测试验证，但未在真机人为制造物理硬件 DM0 挂起。
4. **多分钟热稳态浸泡与独立功耗仪测试（`UNVERIFIED`）**：本轮 60s 短窗内 `NSP` 温升斜率仍达 `+4.04 ~ +5.24°C/min` 且存在 USB 充电状态切换，尚未完成无 USB 供电多分钟热平衡测试。
5. **模型质量（`N/A`）**：本仓库仅验证单 decoder block 精确数值契约，不声称整模型生成质量或吞吐。
